"""Whittaker, Curtis and regular-torus tests. Every GL3 determinant slice is kept."""
from algebra import *

def rank(rows,p):
    piv={}
    for row in rows:
        y=list(row)
        for i in range(len(y)):
            a=y[i]
            if a%p:
                if i in piv:
                    y=[(b-a*c)%p for b,c in zip(y,piv[i])]
                else:
                    piv[i]=[b*pow(a,-1,p)%p for b in y]
                    break
    return len(piv)

def check(q):
    G=Green(q);F=G.F;P=G.P;ps=G.psi;U=F.U();b=q**3;bi=pow(b,-1,P)
    M,A,S,I=F.M,F.A,F.S,F.I
    def ok(t):
        # Simple tests for U intersect w U w^-1, including the phase.
        v=[next(i for i in range(3) if t[i][j]) for j in range(3)]
        return all(M[t[v[i]][i]][int(v[i]+1==v[j])]==M[t[v[j]][j]][int(i+1==j)] for i,j in combinations(range(3),2) if v[i]<v[j])
    T=[t for v in permutations(range(3)) for r in product(F.Z,repeat=3) for t in [F.mono(v,r)] if ok(t)]
    assert len(T)==(q-1)*q*q
    ind={t:i for i,t in enumerate(T)}
    inv=[ind[F.inv(t)] for t in T]
    det=[F.coeff(t)[2] for t in T]
    op=[j for j,t in enumerate(T) if t[2][0] and t[1][1]]
    Z=[[0]*len(G.idx) for t in T]
    for j,t in enumerate(T):
        for u,z in U:
            g=F.mm(t,u)
            Z[j][G.classify(g)]+=ps[F.neg[z]]
        Z[j]=[v*bi%P for v in Z[j]]
    def evalrow(X):return [sum(a*b for a,b in zip(X,Y))%P for Y in Z]
    J=[evalrow(X) for X in G.reps]
    unit=ind[F.one]
    gen=[i for i,v in enumerate(J) if v[unit]]
    assert all(y[unit]==1 or not any(y) for y in J)
    assert len(gen)==len(T) and all(i in gen for i,_,_ in G.reg)
    dim=[X[G.classify(F.one)] for X in G.reps]
    for i,t in enumerate(T):
        h=sum(F.bruhat(F.mm(u,t))[0]==t and all(F.mm(F.mm(F.inv(t),u),t)[k][k]==1 for k in range(3)) and
              all(not F.mm(F.mm(F.inv(t),u),t)[k][l] for k in range(3) for l in range(k)) for u,_ in U)
        for j in range(len(T)):
            assert (sum(dim[k]*J[k][inv[i]]*J[k][j] for k in gen)*b*b-G.N*h*(i==j))%P==0
    # Direct multiplication checked for every pair. Record a separate open matrix with a prescribed coefficient.
    zc=[(j**3+11*j+1)%P for j in range(len(T))]
    om={i:{j:0 for j in op} for i in op}
    for i,t in enumerate(T):
        left=[(F.mm(t,u),ps[F.neg[z]]) for u,z in U]
        for j,s in enumerate(T):
            coef=Counter()
            for x,v in left:
                g=F.mm(x,s)
                w,c=F.bruhat(g)
                a=ind.get(w)
                if a is not None:coef[a]+=v*ps[c]
            short=[(a,y*bi%P) for a,y in coef.items() if y%P]
            for a,y in short:
                assert det[a]==M[det[i]][det[j]]
                if j in om and a in om:om[a][j]=(om[a][j]+zc[i]*y)%P
            assert all((sum(X[a]*y for a,y in short)-X[i]*X[j])%P==0 for X in J if X[unit])
    # Full virtual lifts (also at bad characters) of the corner symbol z.
    approx={i:{j:0 for j in op} for i in op}
    spec=[sum(a*c for a,c in zip(X,zc))%P for X in J]
    for t in range(3):
        xs=G.ts[t];sgn=[1,-1,1][t];D=G.orders[t]
        def add(x,y):return tuple((a+c)%d for a,c,d in zip(x,y,D))
        def neg(x):return tuple(-a%d for a,d in zip(x,D))
        ct={}
        for x in xs:
            pol=G.poly[t,x];r=G.roots[pol][1]
            gs=([1] if r==1 else ([[q+1,1],[1-q,1]][t] if r==2 else
                [[(q+1)*(q*q+q+1),2*q+1,1],[1-q**3,1,1],[(q-1)*(q*q-1),1-q,1]][t]))
            ct[x]=[sgn*sum(a*row[G.idx[pol,j]] for j,a in enumerate(gs))%P for row in Z]
        sym={x:sum(a*c for a,c in zip(y,zc))%P for x,y in ct.items()}
        for y in xs:
            Y=evalrow(G.R[t,G.step(t,y)])
            freq=[G.phase(t,y,x) for x in xs]
            assert all((sgn*Y[j]-sum(ct[x][j]*v for x,v in zip(xs,freq)))%P==0 for j in range(len(T)))
        for i,u,y in G.reg:
            if u==t:assert sum(sym[x]*G.phase(t,y,x) for x in xs)%P==spec[i]
        # Check every torus wedge, without exceptional parameter truncation.
        full={i:{j:0 for j in op} for i in op}
        def nz(i,reg=False,reps=False):
            return [(x,row[i]) for x,row in ct.items() if row[i] and (not reg or G.roots[G.poly[t,x]][1]==1) and (not reps or G.step(t,x)==x)]
        for reg in [False,True]:
            R={i:nz(inv[i],reg,reg) for i in op};C={j:nz(j,reg) for j in op}
            for i in op:
                for j in op:
                    y=b*sum(a*c*sym[neg(add(x,z))] for x,a in R[i] for z,c in C[j])%P
                    if reg:approx[i][j]=(approx[i][j]+y)%P
                    else:full[i][j]=y
        virtual=[evalrow(G.R[t,G.step(t,x)]) for x in xs]
        vs=[sgn*sum(a*c for a,c in zip(row,zc))%P for row in virtual]
        for i in op:
            for j in op:
                assert (full[i][j]*len(xs)-b*sum(X[inv[i]]*X[j]*v for X,v in zip(virtual,vs)))%P==0
    for i in op:
        for j in op:
            assert (om[i][j]*G.N-b*b*sum(dim[a]*spec[a]*J[a][inv[i]]*J[a][j] for a in gen))%P==0
    # Measurements only. All small GL3 upper budgets exceed the matrix order.
    # See check_corner_packets for bad-characteristic tests and negative controls.
    regids={i for i,_,_ in G.reg}
    def audit(R,C):
        col=[tuple(J[a][j] for j in C) for a in gen if a not in regids]
        budget=rank(col,P)
        for t in range(3):
            irr=[x for x in G.ts[t] if len(G.orb[t,G.step(t,x)])<[6,2,3][t]]
            budget+=rank([[G.phase(t,x,y) for y in G.ts[t] if G.poly[t,y][2] in {det[j] for j in C}] for x in irr],P)
        for side in [[inv[i] for i in R],C]:
            cols=[k for k,(pol,j) in enumerate(G.classlist) if G.roots[pol][1]>1]
            budget+=rank([[Z[i][k] for k in cols] for i in side],P)
        residual=rank([[(om[i][j]-approx[i][j])%P for j in C] for i in R],P)
        assert residual<=budget
        return residual,budget
    bydet=[[i for i in op if det[i]==d] for d in F.Z]
    per=[audit(R,C) for R,C in product(bydet,repeat=2)]
    print('Corner GL3/SL3 measurements only',q,'dimension',len(T),'products',len(T)**2,'open',len(op),'residual/budget',audit(op,op),'slices',Counter(per),flush=True)
if __name__=='__main__':
    for q in (2,3,4,5):check(q)
