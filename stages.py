"""Compressed class projection, paths, parabolic cells, rank-one checks in GL3."""
from algebra import *
from random import Random
rand=Random(2606)

def embed(F,g,n):
    r=len(g)
    return tuple(row+(0,)*(n-r) for row in g)+F.eye(n)[r:]

def vmat(F,x,n):
    A=[list(row) for row in F.eye(n)]
    for i,a in enumerate(x):A[i][len(x)]=a
    return tuple(map(tuple,A))

def GL(F,n):
    for w in product(F.R,repeat=n*n):
        g=tuple(tuple(w[n*i:n*i+n]) for i in range(n))
        if F.inv(g) is not None:yield g

def terminal(F,g,m):
    if m==1:return F.bruhat(g)[0]
    # Double translation by V3. Clear a pivot entry of each of the top two rows,
    # then eliminate the remaining translations in the last column.
    M,S,I=F.M,F.S,F.I
    i=next((i for i in range(2) if g[2][i]),2)
    y=[list(a) for a in g]
    for h in range(2):
        t=M[g[h][i]][I[g[2][i]]]
        y[h]=[S[a][M[t][b]] for a,b in zip(g[h],g[2])]
    if i!=2:
        j=1-i;h=next(h for h in range(2) if y[h][j])
        t=M[y[h][2]][I[y[h][j]]];u=M[S[y[2][2]][M[t][y[2][j]]]][I[y[2][i]]]
        for r in range(3):y[r][2]=S[S[y[r][2]][M[t][y[r][j]]]][M[u][y[r][i]]]
    return tuple(map(tuple,y))

def free_reps(F,a):
    if not a:yield ();return
    if a==1:
        for d in F.Z: yield ((d,),)
        return
    assert a==2
    for d in F.Z:
        yield ((d,0),(0,d))
        for s in F.R:yield ((0,F.neg[d]),(1,s))

def forms(F,m):
    for a in range(m+1):
        for w in permutations(range(a,3)):
            if any(w[j-a]==j for j in range(a,m)):continue
            if m-a==2 and w[:2]==(1,0):continue
            for t in product(F.Z,repeat=3-m):
                for B in free_reps(F,a):
                    g=F.mono(tuple(range(a))+w,(1,)*m+t)
                    yield a,B,F.mm(embed(F,B,3),g)

def test_stage(G):
    F,q,P,psi=G.F,G.q,G.P,G.psi
    M,S=F.M,F.S;mm=F.mm
    groups={r:list(GL(F,r)) for r in (0,1,2)}
    def dot(a,b):return F.add(M[i][j] for i,j in zip(a,b))
    f=[(i**3+9*i+7)%P for i in range(len(G.idx))]
    def old(g,m):
        if m==2:return f[G.classify(g)]
        return sum(f[G.classify(mm(vmat(F,(x,y),3),g))]*psi[F.neg[y]] for x,y in product(F.R,repeat=2))%P
    def proj(g,m,y):
        X=list(product(F.R,repeat=m))
        return sum(old(mm(vmat(F,x,3),g),m)*psi[F.neg[dot(y,x)]] for x in X)%P
    for m in [2,1]:
        n=0; sizes=Counter();seen=set()
        H=[(h,embed(F,h,3),embed(F,F.inv(h),3)) for h in groups[m]]
        if m==1: keys=[F.mono(v,t) for v in permutations(range(3)) for t in product(F.Z,repeat=3)]
        else:keys=None
        X=list(product(F.R,repeat=m))
        reps={h[-1]:(u,v) for h,u,v in H}
        for a,B,g in forms(F,m):
            O={terminal(F,mm(mm(u,g),v),m) for h,u,v in H}
            if O & seen:
                assert O<=seen
                continue
            seen.update(O)
            cent=[h for h in groups[a] if mm(h,B)==mm(B,h)]
            V=list(product(F.R,repeat=a));W=list(product(F.R,repeat=m-a))
            orbs=set()
            for x in V: orbs.add(tuple(sorted(tuple(dot(row,x) for row in h) for h in cent)))
            uniq={tuple(sorted(set(J))) for J in orbs}
            assert sum(map(len,uniq))==q**a,(a,B,cent,uniq)
            phi={x:old(mm(vmat(F,x,3),g),m) for x in X}
            for J in uniq:
                for w in W:assert len({phi[x+w] for x in J})==1
            for y in X:
                # Centralizer orbit compression agrees with full Fourier.
                compressed=sum(phi[J[0]+w]*psi[F.neg[dot(y[a:],w)]]*
                               sum(psi[F.neg[dot(y[:a],v)]] for v in J) for w in W for J in uniq)%P
                assert compressed==sum(phi[x]*psi[F.neg[dot(y,x)]] for x in X)%P
                if any(y):
                    u,v=reps[y]
                    assert compressed==proj(mm(mm(u,g),v),m,(0,)*(m-1)+(1,))
                    n+=1
            sizes[(a,len(uniq))]+=1
        if keys is not None:assert seen==set(keys)
        else:
            # If r!=0, translations in ker r move the last column, hence the stabilizer is trivial.
            total=sum(q**(4 if any(g[2][:2]) else 2) for g in seen)
            assert total==G.N,(total,G.N,sizes,len(seen),next((g for g in GL(F,3) if terminal(F,g,m) not in seen),None))
        print('U stage',q,m,'base',sum(sizes.values()),'frequency tests',n,'double orbits',len(seen))
    for w in permutations(range(3)):
        for t in product(F.Z,repeat=3):
            g=F.mono(w,t)
            got=proj(g,1,(1,))
            assert got==sum(psi[F.neg[z]]*f[G.classify(mm(u,g))] for u,z in F.U())%P
    # Degenerate and ordinary Whittaker dimensions, twisted double cosets.
    D={};U=F.U()
    for s,t in product(range(2),repeat=2):
        z=[(u,psi[F.neg[F.A[M[s][u[0][1]]][M[t][u[1][2]]]]]) for u,_ in U]
        D[s,t]=[sum(c*X[G.classify(u)] for u,c in z)*pow(q**3,-1,P)%P for X in G.reps]
    for u,v in product(D,repeat=2):
        bypair=sum(x*y for x,y in zip(D[u],D[v]))
        count=0
        for w in permutations(range(3)):
            for e in product(F.Z,repeat=3):
                ok=all(M[e[i]][u[w[i]] if w[j]==w[i]+1 else 0]==M[e[j]][v[i] if i+1==j else 0]
                       for i,j in combinations(range(3),2) if w[i]<w[j])
                count+=ok
        assert bypair==count
    for i,chi in enumerate(G.reps):
        assert sum(v[i]*(q*q-1 if t else 1)*(q-1 if s else 1) for (s,t),v in D.items())%P==chi[G.classify(F.one)]
    # Jacquet radical on left, all simple characters on right.
    for m in (1,2):
        r=3-m
        for g0 in groups[m]:
            for g1 in groups[r]:
                z=tuple((0,)*r+row for row in g0)+tuple(row+(0,)*m for row in g1)
                inv=F.inv(z)
                allowed=0
                for u,c in U:
                    h=mm(mm(z,u),inv)
                    if all(h[i][j]==int(i==j) for i in range(3) for j in range(3) if i>=m or j<m):
                        allowed+=1
                assert allowed==1
        for subset in combinations(range(3),m):
            if max(subset)==2 and tuple(subset)==tuple(range(r,3)):continue
            assert any(i in subset and i+1 not in subset for i in range(2))
    # n=3 long-element Kloosterman count, with the singular hyperbola included.
    for c,b,a in product(F.Z,repeat=3):
        w=F.mono((2,1,0),(c,b,a));h=F.coeff(w)[2]
        accum=Counter()
        for u,z in U:
            t,v,d=F.coeff(mm(u,w))
            assert d==h
            num=F.add([F.mul(b,b,b),F.neg[F.mul(t,b,b)],M[v][b],F.neg[d]])
            e=M[F.neg[num]][F.I[F.mul(b,b,c)]]
            assert e==F.mul(u[0][1],u[1][2])
            accum[t,v]+=psi[z]
        for t,v in product(F.R,repeat=2):
            num=F.add([F.mul(b,b,b),F.neg[F.mul(t,b,b)],M[v][b],F.neg[h]])
            e=M[F.neg[num]][F.I[F.mul(b,b,c)]]
            assert accum[t,v]==sum(psi[F.A[x][y]] for x,y in product(F.R,repeat=2) if M[x][y]==e)
    print('paths/open radical/Kloosterman',q,'OK',flush=True)

def large(F,n):
    q=F.q;R=F.R;mm=F.mm
    def randU(k):
        return tuple(tuple(rand.randrange(q) if i<j and j>=n-k else int(i==j) for j in range(n)) for i in range(n))
    P,w=splitter(F.p);psi=[pow(w,x%F.p,P) for x in R]
    def wt(u,j):return F.add(u[i][i+1] for i in range(n-j-1,n-1))
    def allU(j):
        pos=[(i,l) for l in range(n-j,n) for i in range(l)]
        for x in product(R,repeat=len(pos)):
            g=list(map(list,F.eye(n)))
            for (i,l),a in zip(pos,x):g[i][l]=a
            yield tuple(map(tuple,g))
    count=0
    for j in range(1,n):
        m=n-j
        for _ in range(8):
            h=randU(n-1)
            while True:
                g=tuple(tuple(rand.choice(R) for i in range(n)) for k in range(n))
                if F.inv(g):break
            a=tuple(rand.choice(R) for i in range(m));v=vmat(F,a,n)
            u=randU(j-1);uv=mm(u,v)
            assert wt(uv,j)==F.A[wt(u,j-1)][a[-1]]
            z=mm(mm(v,u),F.inv(v))
            assert wt(z,j-1)==wt(u,j-1)
            b=F.bruhat(g)[0];assert F.bruhat(mm(mm(h,g),randU(n-1)))[0]==b
            count+=1
        if q**(j*(2*n-j-1)//2)<=5000:
            left={mm(u,vmat(F,a,n)) for u in allU(j-1) for a in product(R,repeat=m)}
            assert left==set(allU(j))
    print('larger flags',n,q,count)
def linked_four():
    # Exhaustive linked left/right elimination test. Packed rows over F2.
    n=4
    F=Field(2)
    def pack(g):return tuple(sum(a<<i for i,a in enumerate(r)) for r in g)
    for m in [1,2,3]:
        O=set();hits=0
        for a in range(m+1):
            for w in permutations(range(a,n)):
                rest=set(range(a,m))
                for j in range(m,n):
                    r=w[j-a]
                    while r<m:
                        rest.discard(r)
                        r=w[r-a]
                if rest:continue
                V=F.mono(tuple(range(a))+w,[1]*n)
                for B in GL(F,a):
                    root=pack(F.mm(embed(F,B,n),V))
                    if root in O:continue
                    hits+=1
                    stack=[root];O.add(root)
                    while stack:
                        g=stack.pop()
                        for j in range(1,n):
                            for i in range(j):
                                for r,t in ([(i,j)] if j>=m else [(i,j),(j,i)]):
                                    L=list(g);L[r]^=L[t]
                                    H=L if j<m else g
                                    R=tuple(x^(((x>>r)&1)<<t) for x in H)
                                    for y in ([R] if j<m else [tuple(L),R]):
                                        if y not in O:O.add(y);stack.append(y)
        assert len(O)==prod(16-2**i for i in range(n))
        print('GL4(2) linked elimination m',m,'orbits',hits,'covered',len(O))
    
if __name__=='__main__':
    for q in (2,3,4,5):test_stage(Green(q));large(Field(q),4)
    large(Field(2),5)
    linked_four()
