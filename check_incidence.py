"""Finite tests for §7.5, using exact finite field arithmetic and character sums."""
from itertools import product
from math import factorial, comb
from collections import defaultdict
from algebra import Field, splitter


def check(q):
    F = Field(q)
    p, A, S, M, inv = F.p, F.A, F.S, F.M, F.I
    K, root = splitter(p)
    psi = [pow(root,j%p,K) for j in F.R]

    def power(x,n):
        return F.mul(*([x]*n))

    def dot(x,y):
        return F.add(M[i][j] for i,j in zip(x,y))

    def prodtrace(a,u,b,v):
        # Flatten X row-wise and Y column-wise to get the trace pairing.
        return F.add([F.neg[b],M[u[0]][F.neg[v[0]]],
                      M[u[1]][F.neg[v[1]]],a])

    U = list(product(F.R,repeat=2))
    rows = {x for x in product(F.R,U) if x[0] != M[x[1][0]][x[1][1]]}
    cols = {x for x in product(F.R,U) if F.neg[x[0]] != M[x[1][0]][x[1][1]]}
    assert len(rows)==len(cols)==q**3-q**2
    # Every entry on the chart and the sign of the frequency in its block.
    for u,v in product(U,repeat=2):
        value=dot(u,v)
        for a in F.R:
            bb=[b for b in F.R if prodtrace(a,u,b,v)==0]
            assert bb==[S[a][value]]
            for s in F.R:
                assert psi[F.neg[M[s][bb[0]]]] == psi[F.neg[M[s][a]]]*psi[M[s][value]]%K
    assert all(sum(psi[M[s][j]] for j in F.R)%K==0 for s in F.Z)

    # Adjoint products F_s^* F_t on one field axis. Other axes tensor.
    for s in F.Z:
        if s==F.neg[1]:
            continue
        r=power(s,p-1)
        for t,scale in [(power(s,p),r),(A[s][1],A[1][inv[s]])]:
            for x,y in product(F.R,repeat=2):
                out=sum(psi[M[z][S[M[t][x]][M[s][y]]]] for z in F.R)%K
                assert out==(q*(y==M[scale][x]))%K
        for x in F.R:
            a=A[1][inv[s]]
            assert S[M[a][A[M[inv[a]][x]][1]]][1]==A[x][inv[s]]
        for x,y,u,v in product(F.R,repeat=4):
            if p==2:
                phase=F.mul(r,u,r,v)
            else:
                deg=p-3
                def base(z,t):
                    return F.mul(power(z,deg),t,v,inv[factorial(deg)%p])
                def term(j):
                    z=A[x][M[j][inv[s]]]
                    return S[base(z,A[y][M[r][u]])][base(z,y)]
                phase=F.add(M[((-1)**(deg-j)*comb(deg,j))%p][term(j)] for j in range(deg+1))
            assert phase==F.mul(s,s,u,v)
        # All differences. Formula with the negative sign on the product.
        for i,j in U:
            z=sum(psi[F.add((F.mul(s,s,a,b),F.mul(s,a,i),F.mul(s,b,j)))] for a,b in U)
            assert z%K==q*psi[F.neg[M[i][j]]]%K

    # Duplicate the scalar labels on the two sides. Sum the incidence entries
    # directly, with no completion at zero frequency (not needed in a matching).
    if q<=5:
        for i,j,k,t in product(F.R,repeat=4):
            s=A[i][j]
            for d in F.R:
                x=sum(psi[S[M[s][a]][M[A[k][t]][b]]] for a,b in product(F.R,repeat=2) if S[a][b]==d)
                assert x%K==(q*psi[M[s][d]]*(s==A[k][t]))%K
    print('Trace chart, shifts, differences, phase kernel q =',q)


def sphere(p,b):
    by_norm=defaultdict(list)
    for x in product(range(1,p//4+1),repeat=b):
        by_norm[sum(a*a for a in x)].append(x)
    X=max(by_norm.values(),key=len)
    assert len(X)>1
    Z={tuple(3*a%p for a in x):x for x in X}
    assert len(Z)==len(X)
    total=0
    for x,y,w in product(X,repeat=3):
        key=tuple((i+j+t)%p for i,j,t in zip(x,y,w))
        if key in Z:
            total+=1
            assert x==y==w==Z[key] and all((2*i)%p for i in x)
    assert total==len(X)
    print('Prime-coordinate matching',p,b,total)



def odd_extension(p):
    """Nontrivial Frobenius AND nonconstant finite differences in one field."""
    q=p*p
    D=next(a for a in range(2,p) if pow(a,(p-1)//2,p)==p-1)
    def add(a,b):
        return (a%p+b%p)%p + p*((a//p+b//p)%p)
    def mul(a,b):
        i,j=a%p,a//p
        k,h=b%p,b//p
        return (i*k+D*j*h)%p+p*((i*h+j*k)%p)
    def power(a,n):
        z=1
        for _ in range(n):
            z=mul(z,a)
        return z

    K,root=splitter(p)
    phase=[pow(root,x%p,K) for x in range(q)]
    count=0
    for s in range(1,q):
        if s==p-1:
            continue
        t=power(s,q-2)
        r=power(s,p-1)
        assert mul(s,t)==1
        assert mul(r,s)==(s%p)+p*((-(s//p))%p)
        assert mul(t,add(s,1))==add(1,t)
        if r!=1:
            count+=1
        n=p-3
        for x in range(q):
            values=[mul(power(add(x,mul(j,t)),n),mul(r,pow(factorial(n),-1,p))) for j in range(n+1)]
            while len(values)>1:
                values=[add(b,mul(p-1,a)) for a,b in zip(values,values[1:])]
            assert values[0]==mul(s,s)
        # Direct 2-axis kernel on several non-prime-subfield displacements.
        for i,j in [(0,p),(1,1+p),(2*p,3+p),(q-1,q-1)]:
            sm=sum(phase[add(mul(mul(s,s),mul(x,y)),mul(s,add(mul(i,x),mul(j,y))))]
                   for x,y in product(range(q),repeat=2))
            assert sm%K==q*phase[mul(p-1,mul(i,j))]%K
    assert count==q-p
    print('Quadratic extension q =',q,'nontrivial Frobenius cases',count)


if __name__=='__main__':
    for p in (5,7):
        odd_extension(p)
    for q in (3,4,5,7,11):
        check(q)
    for p,b in ((11,6),(13,4),(17,3),(29,3)):
        sphere(p,b)
