"""Exact arithmetic for defining characteristic, Fourier packets and Mackey coordinates."""
from stages import *

def fields(F):
    A,M,I,N=F.A,F.M,F.I,F.neg
    R,q,p=F.R,F.q,F.p
    def power(a,k):return F.mul(*([a]*k))
    e=1 if q==p else 2
    def digits(a):return [a//p**i%p for i in range(e)]
    def wt(a):return sum(digits(a))
    def red(a):return (1+(a-1)%(q-1)) if a else 0
    for a,b in product(R,repeat=2):
        for k in R:
            assert power(a,k)==power(a,red(k))
            assert power(A[a][b],p)==A[power(a,p)][power(b,p)]
        assert wt(red(a+b))<=wt(a)+wt(b)
    for i,j in product(range(q-1),repeat=2):
        assert F.add(power(a,i+j) for a in F.Z)==(p-1 if (i+j)%(q-1)==0 else 0)
    # Expand every output moment of u*t(v) under the U3 product. Variables
    # (x,y,z,X,Y,Z) = input and right multiplier after torus scaling.
    words=list(product(R,repeat=3))
    def energy(x):return wt(x[0])+wt(x[1])+4*wt(x[2])
    def val(x,k):return F.mul(*(power(a,i) for a,i in zip(x,k)))
    def polynomial(k):
        poly={(0,)*6:1}
        for j,indices in enumerate([[(0,),(3,)],[(1,),(4,)],[(2,),(5,),(0,4)]]):
            for l,r in enumerate(digits(k[j])):
                for _ in range(r):
                    out=Counter()
                    for ex,c in poly.items():
                        for t in indices:
                            y=list(ex)
                            for i in t:y[i]=red(y[i]+p**l)
                            out[tuple(y)]=(out[tuple(y)]+c)%p
                    poly={t:c for t,c in out.items() if c}
        return poly
    pol={k:polynomial(k) for k in words}
    for k,d in pol.items():
        for x in d:
            u,v=x[:3],x[3:]
            h=energy(k)-energy(u)
            assert h>=0 and (h>0 or (u==k and sum(v)==0))
            assert sum(a!=b for i,j in zip(k,u) for a,b in zip(digits(i),digits(j)))+sum(wt(i) for i in v)<=6*h
    points=list(product(words,repeat=2))
    vals={x:{k:val(x,k) for k in words} for x in words}
    for x,y in points:
        z=A[x[0]][y[0]],A[x[1]][y[1]],A[A[x[2]][y[2]]][M[x[0]][y[1]]]
        assert F.mm(F.unit(*x),F.unit(*y))==F.unit(*z)
        for k,d in pol.items():
            assert vals[z][k]==F.add(F.mul(c,vals[x][i[:3]],vals[y][i[3:]]) for i,c in d.items())
    for a,b,c in product(F.Z,repeat=3):
        t=F.mono((0,1,2),(a,b,c));it=F.inv(t)
        for y in words:
            w=F.mul(a,I[b],y[0]),F.mul(b,I[c],y[1]),F.mul(a,I[c],y[2])
            assert F.mm(F.mm(t,F.unit(*y)),it)==F.unit(*w)
    print('moments GL/SL',q,'inputs',len(points),'all',len(words),'outputs')
    
def packets(F):
    q=F.q;R=F.R;M=F.M
    # Fixed prime fields, including non-semisimple torus cases.
    for l in (2,3,5):
        if l==F.p:continue
        for m in (1,2):
            X=list(product(R,repeat=m))
            lines=[x for x in X if any(x) and next(a for a in x if a)==1]
            V={x:(i*i+7*i+3)%l for i,x in enumerate(X)}
            def dot(a,b):return F.add(M[i][j] for i,j in zip(a,b))
            W={(h,t):sum(V[x] for x in X if dot(x,h)==t)%l for h,t in product(lines,R)}
            for x in X:
                z=sum(W[h,dot(x,h)] for h in lines)
                assert (z-((q**(m-1)-1)//(q-1))*sum(V.values())-q**(m-1)*V[x])%l==0
            # Ring-packet Fourier and inverse, including zero-sum projection.
            X=list(product(R,repeat=m));d={(x,t):(3*i*i+i//2+i+1)%l for i,(x,t) in enumerate(product(X,R))}
            mu={x:sum(d[x,t] for t in R)*pow(q,-1,l)%l for x in X}
            y={(h,t):sum(d[x,F.S[t][dot(x,h)]]-mu[x] for x in X)%l for h,t in product(X,R)}
            for x,t in product(X,R):
                assert (sum(y[h,F.A[t][dot(x,h)]] for h in X)-len(X)*(d[x,t]-mu[x]))%l==0
        # Fourier chirp lifts via projective incidence: a+xy=b
        pts=[(x,t,1) for x,t in product(R,repeat=2)]
        for y,b in product(R,repeat=2):
            assert all((F.A[t][M[x][y]]==b)==(F.add([M[x][y],t,F.neg[b]])==0) for x,t,_ in pts)
    print('projective packets',q)

def mackey(F):
    # All lines and planes in dimension 3. Verify the two P-orbits and induced
    # translation stabilizers, affine section phases and character branching.
    R=F.R;q=F.q;M=F.M;S=F.S;A=F.A
    X=list(product(R,repeat=2))
    def dot(a,b):return F.add(M[i][j] for i,j in zip(a,b))
    def add(a,b):return tuple(A[i][j] for i,j in zip(a,b))
    def sub(a,b):return tuple(S[i][j] for i,j in zip(a,b))
    lines=[x for x in X if any(x) and next(a for a in x if a)==1]
    GL2=list(GL(F,2));P,w=splitter(F.p)
    def psi(a):return pow(w,a%F.p,P)
    for r in [0,1,2]:
        for basis in [[()],[ (x,) for x in lines ],[F.eye(2)]][r]:
            B=set(tuple(F.add(M[x][v[i]] for x,v in zip(t,basis)) for i in range(2)) for t in product(R,repeat=r))
            reps={x:min(add(x,b) for b in B) for x in X}
            Y=sorted(set(reps.values()))
            assert len(Y)*len(B)==q*q
            for u in X:
                assert all((reps[add(u,x)]==x)==(u in B) for x in Y)
            if r in [0,1]:
                for y in Y:
                    W={tuple(add(b,tuple(M[t][v] for v in y)))+(t,) for b in B for t in R}
                    for x in X:
                        z=reps[add(x,y)]
                        target={tuple(add(b,tuple(M[t][v] for v in z)))+(t,) for b in B for t in R}
                        assert {add(a,tuple(M[t][v] for v in x))+(t,) for *a,t in W}==target
            for lam in X:
                for x,y in product(X,Y):
                    z=reps[add(x,y)]
                    b=sub(add(x,y),z)
                    assert b in B and psi(dot(lam,b))*psi(dot(lam,z))%P==psi(dot(lam,x))*psi(dot(lam,y))%P
                for h in GL2:
                    # h fixes lambda iff lambda h = lambda
                    if tuple(dot(lam,v) for v in zip(*h))!=lam:continue
                    def act(u):return tuple(dot(row,u) for row in h)
                    C={act(u) for u in B}
                    assert len(C)==len(B)
                    for y in Y:
                        z=min(add(act(y),b) for b in C)
                        b=sub(act(y),z)
                        assert b in C and psi(dot(lam,b))*psi(dot(lam,z))%P==psi(dot(lam,y))
            for lam in X:
                assert sum(all(dot(lam,x)==dot(v,x) for x in B) for v in X)==len(Y)
    print('Mackey',q,'order',len(GL2),'lines',len(lines))
    
def symp(F):
    R=F.R;M=F.M;N=F.neg;q=F.q
    def T(g):return tuple(zip(*g))
    def U(a,x,y,z):
        return ((1,a,F.A[x][M[a][y]],F.A[y][M[a][z]]),(0,1,y,z),(0,0,1,0),(0,0,N[a],1))
    J=((0,0,1,0),(0,0,0,1),(N[1],0,0,0),(0,N[1],0,0))
    V=list(product(R,repeat=4))
    for v in V:
        u=U(*v);assert F.mm(F.mm(T(u),J),u)==J
    for _ in range(500):
        a,x,y,z=rand.choice(V);b,X,Y,Z=rand.choice(V)
        L=F.mm(U(a,x,y,z),U(b,X,Y,Z))
        W=U(F.A[a][b],F.add([x,X,N[M[b][y]],N[M[b][y]],F.mul(b,b,z)]),F.add([y,Y,N[M[b][z]]]),F.A[z][Z])
        assert L==W
    print('Sp4',q,'coordinates',len(V))
if __name__=='__main__':
    for q in (2,3,4,5):
        F=Field(q)
        packets(F);mackey(F);symp(F);fields(F)
