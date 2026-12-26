"""Exact matrix-unit test of the GL3 Fourier transform on every standardized path pair.
The splitting prime permits the use of dual bases instead of complex square roots.
This is independent of the asymptotic cost proof for applying the basis changes.
"""
from algebra import *
from corner import rank
from functools import lru_cache

def invert(X,p):
    r=len(X)
    Y=[list(row)+[int(i==j) for j in range(r)] for i,row in enumerate(X)]
    for i in range(r):
        assert any(Y[j][i]%p for j in range(i,r)),(X,Y,p,i)
        h=next(j for j in range(i,r) if Y[j][i]%p)
        Y[i],Y[h]=Y[h],Y[i]
        Y[i]=[v*pow(Y[i][i],-1,p)%p for v in Y[i]]
        for j in range(r):
            if i!=j:
                Y[j]=[(a-Y[j][i]*b)%p for a,b in zip(Y[j],Y[i])]
    return [v[r:] for v in Y]

def check(q):
    G=Green(q);F=G.F;P=G.P;psi=G.psi
    M,A,N,Z=F.M,F.A,F.neg,F.Z
    W=list(product([0,1],repeat=2)); U=F.U();qi=pow(q**3,-1,P)
    T=[F.mono(w,t) for w in permutations(range(3)) for t in product(Z,repeat=3)]
    ix={t:i for i,t in enumerate(T)};inv=[ix[F.inv(t)] for t in T]
    one=ix[F.one]
    def stab(t):
        v=[next(i for i in range(3) if t[i][j]) for j in range(3)]
        return [(i,j,v[i],v[j],t[v[i]][i],t[v[j]][j]) for i,j in combinations(range(3),2) if v[i]<v[j]]
    st=[stab(t) for t in T]
    def ok(i,h,k):
        return all(M[a][h[x] if x+1==y else 0]==M[b][k[r] if r+1==s else 0] for r,s,x,y,a,b in st[i])
    T0={(h,k):[i for i in range(len(T)) if ok(i,h,k)] for h,k in product(W,repeat=2)}
    def phase(u,h):return A[M[h[0]][u[0][1]]][M[h[1]][u[1][2]]]
    uData={h:[(u,psi[N[phase(u,h)]]*qi%P) for u,_ in U] for h in W}
    dim=[X[G.classify(F.one)] for X in G.reps]
    mult={h:[] for h in W}
    for h in W:
        vals=[(G.classify(u),c) for u,c in uData[h]]
        mult[h]=[sum(X[i]*c for i,c in vals)%P for X in G.reps]
    anchor=[next(h for h in reversed(W) if mult[h][i]==1) for i in range(len(dim))]
    assert sum(dim[i]**2 for i in range(len(dim)))%P==G.N%P
    jval=[{} for _ in dim]
    for h in set(anchor):
        R=[i for i in range(len(dim)) if anchor[i]==h]
        for t in T0[h,h]:
            vals=[(G.classify(F.mm(T[t],u)),c) for u,c in uData[h]]
            for i in R:jval[i][t]=sum(G.reps[i][l]*c for l,c in vals)%P
    assert all(vals[one]==1 for vals in jval)

    # Evaluate e_h t_x e_k t_y e_l in the e_h,e_l double coset basis.
    @lru_cache(None)
    def mul(h,x,k,y,l):
        if x==one and k==h:return ((y,1),) if ok(y,k,l) else ()
        if y==one and k==l:return ((x,1),) if ok(x,h,k) else ()
        ans=Counter()
        for u,c in uData[k]:
            g=F.mm(F.mm(T[x],u),T[y])
            B=list(map(list,g));z=0;used=set()
            for j in range(3):
                i=next(i for i in (2,1,0) if i not in used and B[i][j])
                used.add(i);r=F.I[B[i][j]]
                for a in range(i):
                    if B[a][j]:
                        v=M[B[a][j]][r]
                        if a+1==i and h[a]:z=A[z][v]
                        for b in range(j,3): B[a][b]=F.S[B[a][b]][M[v][B[i][b]]]
                if j<2 and l[j]:z=A[z][M[B[i][j+1]][r]]
                for b in range(j+1,3):B[i][b]=0
            t=ix[tuple(map(tuple,B))]
            if ok(t,h,l):ans[t]+=c*psi[z]
        return tuple((v,c%P) for v,c in ans.items() if c%P)
    @lru_cache(None)
    def gram(i,x,h,y):
        z=anchor[i]
        return sum(c*jval[i][v] for v,c in mul(z,x,h,y,z))%P
    bases={}
    for i,z in enumerate(anchor):
        for h in W:
            r=mult[h][i]
            if not r:continue
            # Pick functionals and vectors from the rank-one corner by elimination.
            xs=[];ys=[];L=[one] if h==z else T0[z,h]
            for t in L:
                xs.append(t);ys.append(inv[t])
                a=[[gram(i,x,h,y) for y in ys] for x in xs]
                if rank(a,P)==r:break
            assert rank(a,P)==r
            def pick(mat):
                ids=[]
                for j,v in enumerate(mat):
                    if rank([mat[k] for k in ids]+[v],P)>len(ids):ids.append(j)
                return ids
            xr=[xs[j] for j in pick(a)];yr=[ys[j] for j in pick(list(zip(*a)))]
            a=[[gram(i,x,h,y) for y in yr] for x in xr]
            assert len(xr)==len(yr)==rank(a,P)==r,(i,h,xr,yr,a,r)
            bases[i,h]=xr,yr,invert(a,P)
    print('anchors',q,'products cached',mul.cache_info().currsize,flush=True)
    @lru_cache(None)
    def mapped(h,k,t,i):
        # Coordinates of pi(e_h t e_k) in independently chosen, paired bases.
        z=anchor[i];xs,_,ai=bases[i,h];ys=bases[i,k][1]
        data=[]
        for x in xs:
            coeff=mul(z,x,h,t,k)
            data.append([sum(c*gram(i,v,k,y) for v,c in coeff)%P for y in ys])
        return tuple(tuple(sum(a*b for a,b in zip(row,col))%P for col in zip(*data)) for row in ai)
    counts=[]
    for h,k in product(W,repeat=2):
        labels=[i for i in range(len(dim)) if mult[h][i] and mult[k][i]]
        L=T0[h,k];counts.append(len(L))
        assert sum(mult[h][i]*mult[k][i] for i in labels)==len(L)
        if W.index(h)>W.index(k):continue
        rows=[];cols=[]
        for t in L:
            row=[];col=[]
            for i in labels:
                a=mapped(h,k,t,i)
                row.extend(x for v in a for x in v)
                b=mapped(k,h,inv[t],i)
                col.extend(x*dim[i]%P for v in zip(*b) for x in v)
            rows.append(row);cols.append(col)
        for t,row in zip(L,rows):
            wt=G.N*qi*qi*pow(q,len(st[t]),P)%P
            for s,col in zip(L,cols):
                assert sum(a*b for a,b in zip(row,col))%P==(wt if t==s else 0),(q,h,k,t,s)
        # Determinant-one inputs are a subset of the orthogonal columns above.
        assert len(L)==len([t for t in L if F.coeff(T[t])[2]==1])*(q-1) or gcd(q-1,3)>1
    paths={h:(q-1 if h[0] else 1)*(q*q-1 if h[1] else 1) for h in W}
    total=sum(paths[h]*paths[k]*len(T0[h,k]) for h,k in product(W,repeat=2))
    assert total==G.N
    for i in range(len(dim)):
        assert sum(paths[h]*mult[h][i] for h in W)%P==dim[i]
    # Clifford decomposition on determinant one. Choose the weight line of a rank-one
    # anchor to have self-twist eigenvalue 1. A column e_h t e_anchor then has
    # eigenvalue omega(det t). Test this intertwining equation in every mixed block.
    ds=[F.logs.index(F.coeff(t)[2]) for t in T]
    cls=[F.logs.index(pol[2]) for pol,j in G.classlist]
    root=pow(G.w,G.L//(q-1),P)
    seen=set();sizes=[];split=[]
    for i,chi in enumerate(G.reps):
        if i in seen:continue
        orbit=[G.reps.index([x*pow(root,k*j,P)%P for x,j in zip(chi,cls)]) for k in range(q-1)]
        seen.update(orbit)
        a=orbit.count(i)
        assert (q-1)==len(set(orbit))*a
        n=sum(paths[h]*mult[h][i] for h in W)
        if a==1:
            sizes.append(n)
            continue
        assert a==3 and q==4
        dims=Counter()
        for h in W:
            if mult[h][i]:
                for y in bases[i,h][1]:
                    # V3 transport can be special linear, V2 traverses all determinants.
                    for c in (range(q-1) if h[0] else [0]):
                        dims[(ds[y]+c)%a]+=(q*q-1 if h[1] else 1)
        assert len(dims)==a and set(dims.values())=={n//a} and sum(dims.values())==n
        sizes.extend(dims.values());split.append(n)
        for h,k in product(W,repeat=2):
            if not mult[h][i] or not mult[k][i]:continue
            for t in T0[h,k]:
                U0=mapped(h,k,t,i)
                for r,y in enumerate(bases[i,h][1]):
                    for c,z in enumerate(bases[i,k][1]):
                        assert (ds[y]-ds[z]-ds[t])%a==0 or U0[r][c]==0
    assert len(seen)==len(G.reps) and sum(x*x for x in sizes)==G.N//(q-1)
    print('SL3',q,'degrees',dict(sorted(Counter(sizes).items())),'split from',split,flush=True)
    print('All standardized GL3 Fourier blocks',q,'widths',counts,'total',total,'graded products',mul.cache_info().currsize,flush=True)
    mul.cache_clear();mapped.cache_clear();gram.cache_clear()
if __name__=='__main__':
    for q in (2,3,4,5):check(q)
