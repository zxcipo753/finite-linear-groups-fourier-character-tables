"""Construct and verify actual linked elimination witnesses, independently of stages.py.
Uses prime fields. The residual invertible block is left in its own basis.
"""
from random import Random
from collections import Counter
rng=Random(71537)
stats=Counter()
def eye(n):return [[int(i==j) for j in range(n)] for i in range(n)]
def mul(x,y,*rest):
    z=[[sum(a*b for a,b in zip(u,v))%p for v in zip(*y)] for u in x]
    return mul(z,*rest) if rest else z
def inv(g):
    n=len(g);a=[x+y for x,y in zip(g,eye(n))]
    for j in range(n):
        k=next(k for k in range(j,n) if a[k][j])
        a[k],a[j]=a[j],a[k];iv=pow(a[j][j],-1,p)
        a[j]=[x*iv%p for x in a[j]]
        for l in range(n):
            if l!=j:a[l]=[(x-a[l][j]*y)%p for x,y in zip(a[l],a[j])]
    return [x[n:] for x in a]
def corner(g,n):return [r[:n] for r in g[:n]]
def lift(A,n):
    k=len(A);return [r+[0]*(n-k) for r in A]+eye(n)[k:]
def perm(indices):return [eye(len(indices))[i] for i in indices]
def T(a):return list(map(list,zip(*a)))
def shuffle(s):return rng.sample(list(s),len(s))
def verify(g,m,out,inc,L,R,a):
    n=len(g)
    for X,ord0 in [(L,out),(R,inc)]:
        for k,i in enumerate(ord0):
            assert all(X[i][l]==0 for l in list(range(m))+ord0[:k]) and X[i][i]==1
    assert mul(corner(L,m),corner(R,m))==eye(m)
    A=mul(L,g,R)
    assert a<=m
    inv(corner(A,a))
    assert not any(A[i][j] for i in range(n) for j in range(n) if (i<a)!=(j<a))
    f={}
    for j in range(a,n):
        i,=[k for k in range(a,n) if A[k][j]]
        if j<m:assert A[i][j]==1
        f[j]=i
    assert len(set(f.values()))==n-a
    for j in range(a,m):
        for _ in range(m+1):
            if j>=m:break
            j=f[j]
        assert j>=m
    return A

def reduce_linked(g,m,out,inc,level=1):
    n=len(g);order=list(range(m))+out;cols=list(range(m))+inc
    L,R=eye(n),eye(n);x=[r[:] for r in g];used=set()
    for h,j in enumerate(cols):
        i=next(k for k in reversed(order) if k not in used and x[k][j])
        used.add(i);iv=pow(x[i][j],-1,p)
        for k in order[:order.index(i)]:
            c=x[k][j]*iv%p
            for X in (L,x):X[k]=[(u-c*v)%p for u,v in zip(X[k],X[i])]
        for l in cols[h+1:]:
            c=x[i][l]*iv%p
            for X in (R,x):
                for row in X:row[l]=(row[l]-c*row[j])%p
    f=[next(k for k in range(n) if x[k][j]) for j in range(n)]
    E=shuffle([j for j in range(m) if f[j]<m]);e=len(E)
    D=list(range(e,m));r=len(D)
    c=E+shuffle([j for j in range(m) if f[j]>=m])+list(range(m,n))
    b=[f[j] for j in E]+shuffle([f[j] for j in inc if f[j]<m])+list(range(m,n))
    L=mul(perm(b),L);R=mul(R,T(perm(c)));w=mul(L,g,R)
    for i in range(m):
        iv=pow(next(t for t in w[i] if t),-1,p);L[i]=[iv*t%p for t in L[i]]
    for j in D:
        iv=pow(next(row[j] for row in w if row[j]),-1,p)
        for row in R:row[j]=iv*row[j]%p
    w=mul(L,g,R)
    C=inv(mul(corner(L,m),corner(R,m)))
    C0=lift(C,n);L=mul(C0,L)
    stats['levels']=max(stats['levels'],level)
    if not r:a=m
    else:
        incoming={i:next(j for j in inc if w[i][j]) for i in D}
        outgoing={j:next(i for i in out if w[i][j]) for j in D}
        newout=sorted(D,key=lambda j:out.index(outgoing[j]))
        newinc=sorted(D,key=lambda i:inc.index(incoming[i]))
        if newout!=newinc:stats['different_inner_orders']+=1
        S0,R0,a=reduce_linked(C,e,newout,newinc,level+1)
        M,N=lift(S0,n),lift(R0,n)
        left,right=eye(n),eye(n)
        Y=mul(N,w,M)
        for i in range(e):
            for j in D:
                left[i][outgoing[j]]=Y[i][j]
                right[i][incoming[j]]=N[i][j]
        for i in D:
            for j in D:
                left[outgoing[i]][outgoing[j]]=S0[i][j]
                right[incoming[i]][incoming[j]]=R0[i][j]
        assert Y==mul(left,w,right)
        L=mul(M,C0,left,inv(C0),L);R=mul(R,right,inv(M))
        assert mul(L,g,R)==mul(lift(mul(S0,C,R0),n),w)
    X=mul(L,g,R);diag=eye(n)
    for j in range(a,m):
        v=1;k=j
        for t in range(m+1):
            if k>=m:break
            i=next(u for u in range(n) if X[u][k]);v=v*X[i][k]%p;k=i
        assert k>=m
        diag[j][j]=v
    L=mul(diag,L);R=mul(R,inv(diag))
    verify(g,m,out,inc,L,R,a);stats['nodes']+=1
    return L,R,a

def random_g(n):
    g=eye(n)
    for _ in range(n*n+5):
        i,j=rng.sample(range(n),2)
        c=rng.randrange(1,p)
        g[i]=[(a+c*b)%p for a,b in zip(g[i],g[j])]
    return shuffle([[(x*t)%p for x in r] for r,t in zip(g,[rng.randrange(1,p) for _ in g])])
if __name__=='__main__':
    for p in [2,3,5,11]:
        stats.clear()
        for n in range(2,10):
            for m in range(1,n):
                for i in range(10):
                    g=random_g(n)
                    if i==0:g=perm(list(range(1,n))+[0])
                    if i==1:g=eye(n)
                    ss=list(range(m,n))
                    out,inc=(ss,ss) if i<5 else (shuffle(ss),shuffle(ss))
                    L,R,a=reduce_linked(g,m,out,inc)
                    stats['tests']+=1
        assert stats['tests']==360 and stats['different_inner_orders']>0
        print('p=%d'%p,dict(stats),flush=True)
