"""Small fields, matrices and GL3 torus/Green data. Pure Python, no floating point."""
import os
os.environ['OMP_NUM_THREADS']='1'
from itertools import product, permutations, combinations
from math import gcd, isqrt
from collections import Counter,defaultdict

def prod(seq):
    a=1
    for b in seq: a*=b
    return a

def factors(n):
    return [i for i in range(2,n+1) if n%i==0 and all(i%j for j in range(2,isqrt(i)+1))]

def lcm(a,b): return a*b//gcd(a,b)

def splitter(n):
    v=n+1
    while any(v%i==0 for i in range(2,isqrt(v)+1)): v+=n
    for i in range(2,v):
        w=pow(i,(v-1)//n,v)
        if all(pow(w,n//r,v)!=1 for r in factors(n)):
            return v,w

class Field:
    def __init__(self,q):
        self.q=q
        self.p=p=2 if q==4 else q
        self.R=R=range(q)
        self.Z=range(1,q)
        self.A=A=[[x^y if q==4 else (x+y)%q for y in R] for x in R]
        self.neg=N=[A[x].index(0) for x in R]
        self.S=[[A[x][N[y]] for y in R] for x in R]
        self.M=M=[[x*y%q for y in R] for x in R] if q!=4 else [[0]*4,[0,1,2,3],[0,2,3,1],[0,3,1,2]]
        self.I=[0]+[M[x].index(1) for x in self.Z]
        self.logs=next(ls for ls in (self.powers(z) for z in self.Z) if len(ls)==q-1)
        self.one=self.eye(3)
    def powers(self,x):
        out=[]; v=1
        while v not in out:
            out.append(v);v=self.M[v][x]
        return out
    def add(self,xs):
        t=0
        for x in xs:t=self.A[t][x]
        return t
    def mul(self,*xs):
        t=1
        for x in xs:t=self.M[t][x]
        return t
    def eye(self,n):
        return tuple(tuple(int(i==j) for j in range(n)) for i in range(n))
    def mm(self,x,y):
        A,M=self.A,self.M
        if len(x)==3==len(y)==len(y[0]):
            (a,b,c),(d,e,f),(g,h,i)=y
            return tuple((A[A[M[r][a]][M[s][d]]][M[t][g]],A[A[M[r][b]][M[s][e]]][M[t][h]],A[A[M[r][c]][M[s][f]]][M[t][i]]) for r,s,t in x)
        return tuple(tuple(self.add(self.M[a][b] for a,b in zip(row,col)) for col in zip(*y)) for row in x)
    def inv(self,x):
        n=len(x)
        B=[list(u+v) for u,v in zip(x,self.eye(n))]
        for j in range(n):
            k=next((i for i in range(j,n) if B[i][j]),None)
            if k is None:return None
            B[j],B[k]=B[k],B[j]
            B[j]=[self.M[self.I[B[j][j]]][u] for u in B[j]]
            for i in range(n):
                if i!=j:
                    B[i]=[self.S[u][self.M[B[i][j]][v]] for u,v in zip(B[i],B[j])]
        return tuple(tuple(row[n:]) for row in B)
    def unit(self,x,y,z):
        return ((1,x,z),(0,1,y),(0,0,1))
    def U(self):
        return [(self.unit(x,y,z),self.A[x][y]) for x,y,z in product(self.R,repeat=3)]
    def coeff(self,x):
        (a,b,c),(d,e,f),(g,h,i)=x
        A,S,M=self.A,self.S,self.M
        j=S[M[e][i]][M[f][h]]
        return A[A[a][e]][i],A[j][A[S[M[a][e]][M[b][d]]][S[M[a][i]][M[c][g]]]],A[S[M[a][j]][M[b][S[M[d][i]][M[f][g]]]]][M[c][S[M[d][h]][M[e][g]]]]
    def mono(self,p,t):
        return tuple(tuple(t[j] if p[j]==i else 0 for j in range(len(p))) for i in range(len(p)))
    def bruhat(self,g):
        X=[list(row) for row in g]
        A,S,M,I=self.A,self.S,self.M,self.I
        n=len(X); z=0;used=set()
        for j in range(n):
            i=next(i for i in reversed(range(n)) if i not in used and X[i][j])
            used.add(i); r=I[X[i][j]]
            for h in range(i):
                if X[h][j]:
                    t=M[X[h][j]][r]
                    if h+1==i:z=A[z][t]
                    for k in range(j,n):X[h][k]=S[X[h][k]][M[t][X[i][k]]]
            if j+1<n:z=A[z][M[X[i][j+1]][r]]
            for k in range(j+1,n):X[i][k]=0
        return tuple(map(tuple,X)),z
    def diagdiff(self,g,a):
        return tuple(tuple(self.S[v][a] if i==j else v for j,v in enumerate(row)) for i,row in enumerate(g))

def extension(F,d):
    # Return trace, second coefficient, norm and log of embedded ground-field units.
    q=F.q; n=q**d-1
    if d==1:return [(v,0,v) for v in F.logs],list(range(n))
    A,M,N=F.A,F.M,F.neg
    for coeff in product(F.R,repeat=d):
        if not coeff[0]:continue
        seq=[];x=(1,)+(0,)*(d-1)
        while x not in seq:
            seq.append(x)
            x=tuple(A[a][M[x[-1]][b]] for a,b in zip((0,)+x[:-1],coeff))
        if len(seq)==n:break
    assert len(seq)==n
    if q>2:
        h=next(h for h in range(1,n) if gcd(h,n)==1 and seq[h*(n//(q-1))%n][0]==F.logs[1])
        seq=[seq[h*i%n] for i in range(n)]
    def ground(x):
        assert all(v==0 for v in x[1:])
        return x[0]
    def add(xs):return ground([F.add(t) for t in zip(*xs)])
    out=[]
    for i in range(n):
        ex=[i*q**r for r in range(d)]
        out.append((add([seq[r%n] for r in ex]),add([seq[(r+s)%n] for r,s in combinations(ex,2)]) if d==3 else 0,ground(seq[sum(ex)%n])))
    return out,[seq.index((a,)+(0,)*(d-1)) for a in F.logs]

class Green:
    # Types are ordered by extensions 111, 21, 3. Rows are characters over a splitting prime.
    def __init__(self,q):
        self.F=F=Field(q);self.q=q
        N=q-1;B=q*q-1;C=q**3-1
        E=[None]+[extension(F,d) for d in range(1,4)]
        L=lcm(lcm(B,C),F.p);P,w=splitter(L)
        self.L,self.P,self.w=L,P,w
        self.psi=[pow(w,L//F.p*(x%F.p),P) for x in F.R]
        self.parts=[(1,1,1),(2,1),(3,)]
        self.orders=[(N,N,N),(B,N),(C,)]
        self.ts=[list(product(*map(range,D))) for D in self.orders]
        self.roots={}; self.classlist=[];self.poly={};self.orb={};self.typeof={}
        self.simple={}
        def step(t,x):
            if not t:return tuple(sorted(x))
            return min(tuple(v*q**j%d for v,d in zip(x,self.orders[t])) for j in range(self.parts[t][0]))
        # orbit action on one extension component (Frobenius) and split permutations
        self.step=step
        for t in range(3):
            for x in self.ts[t]:
                vals=[E[d][0][i] for d,i in zip(self.parts[t],x)]
                tr=F.add(v[0] for v in vals)
                u=F.add([v[2] if d==2 else v[1] for v,d in zip(vals,self.parts[t])]+[F.M[a[0]][b[0]] for a,b in combinations(vals,2)])
                h=F.mul(*(v[2] for v in vals))
                self.poly[t,x]=pol=(tr,u,h)
                a=[F.logs[i] for d,i in zip(self.parts[t],x) if d==1]
                if t:
                    d=self.parts[t][0];lg=E[d][1]
                    if x[0] in lg:a.extend([F.logs[lg.index(x[0])]]*d)
                rep=next((v for v in a if a.count(v)>1),None)
                data=(rep,a.count(rep)) if rep else (None,1)
                assert self.roots.setdefault(pol,data)==data
                if not rep:assert self.typeof.setdefault(pol,t)==t
                self.orb.setdefault((t,step(t,x)),[]).append(x)
        self.classlist=[(pol,j) for pol,(_,r) in sorted(self.roots.items()) for j in range(r)]
        self.idx={a:i for i,a in enumerate(self.classlist)}
        assert len(self.roots)==N*q*q
        self.N=(q**3-1)*(q**3-q)*(q**3-q*q)
        def size(pol,j):
            a,r=self.roots[pol]
            if r==1:c=prod(self.orders[self.typeof[pol]])
            if r==2:c=([q*B*N,q*N][j])*N
            if r==3:c=[self.N,q**3*N*N,q*q*N][j]
            assert self.N%c==0
            return self.N//c
        self.sizes=[size(*cl) for cl in self.classlist]
        assert sum(self.sizes)==self.N
        self.R={}
        for (t,x),orb in self.orb.items():
            row=[0]*len(self.idx)
            for y in self.ts[t]:
                pol=self.poly[t,y];r=self.roots[pol][1]
                if r==1:greens=[1]
                if r==2:greens=[[q+1,1],[1-q,1]][t]
                if r==3:greens=[[(q+1)*(q*q+q+1),2*q+1,1],[1-q**3,1,1],[(q-1)*B,1-q,1]][t]
                v=self.phase(t,x,y)
                for j,b in enumerate(greens):
                    i=self.idx[pol,j];row[i]=(row[i]+b*v)%P
            self.R[t,x]=row
        self.reps=[];self.reg=[]
        def combine(terms):
            vec=[0]*len(self.idx)
            for h,t,x in terms:
                y=self.R[t,step(t,x)]
                vec=[(a+h*b)%P for a,b in zip(vec,y)]
            return vec
        def make(terms,den=1):
            return [v*pow(den,-1,P)%P for v in combine(terms)]
        for (t,x),orb in self.orb.items():
            if len(orb)==[6,2,3][t]:
                self.reg.append((len(self.reps),t,x));self.reps.append(make([([1,-1,1][t],t,x)]))
        for i,j in product(range(N),repeat=2):
            a=(0,(i,i,j)); b=(1,(i*(q+1),j))
            if i!=j:
                for e in [1,-1]:self.reps.append(make([(1,*a),(e,*b)],2))
            else:
                c=(2,(i*(q*q+q+1),))
                for d,e,f in [(1,3,2),(1,-3,2),(2,0,-2)]:
                    self.reps.append(make([(d,*a),(e,*b),(f,*c)],6))
        assert len(self.reps)==len(self.idx)
    def phase(self,t,x,y):
        return pow(self.w,sum(a*b*(self.L//d) for a,b,d in zip(x,y,self.orders[t])),self.P)
    def classify(self,g):
        F=self.F; pol=F.coeff(g);a,r=self.roots[pol]
        if r==1:return self.idx[pol,0]
        D=F.diagdiff(g,a)
        if r==3 and not any(map(any,D)):return self.idx[pol,0]
        A,M=F.A,F.M
        high=any(M[u[i]][v[j]]!=M[u[j]][v[i]] for u,v in combinations(D,2) for i,j in combinations(range(3),2))
        return self.idx[pol,r-2+int(high)]
    def check(self):
        P,w,F,q=self.P,self.w,self.F,self.q
        def bar(v):return pow(v,-1,P)
        def invclass(pol,j):
            t,u,d=pol;y=F.I[d]
            return self.idx[(F.M[u][y],F.M[t][y],y),j]
        invs=[invclass(*cl) for cl in self.classlist]
        unit=self.classify(F.one)
        for i,X in enumerate(self.reps):
            for j,Y in enumerate(self.reps):
                assert sum(a*Y[k]*b for a,k,b in zip(X,invs,self.sizes))%P==self.N*(i==j)%P
        for i,t,x in self.reg:
            assert self.reps[i][unit]==self.N//q**3//prod(self.orders[t])%P
        # Project to SL3, compare restrictions and splitting by determinant twists.
        cols=[i for i,(pol,j) in enumerate(self.classlist) if pol[2]==1]
        S=self.N//(q-1)
        rst=Counter(tuple(X[k] for k in cols) for X in self.reps)
        for X in self.reps:
            norm=sum(X[k]*X[invs[k]]*self.sizes[k] for k in cols)*pow(S,-1,P)%P
            assert gcd(3,q-1)%norm==0 and norm*rst[tuple(X[k] for k in cols)]==q-1,(norm,rst[tuple(X[k] for k in cols)],self.reps.index(X))
        print('Green GL/SL',q,'mod',P,'classes',len(self.reps),'regular labels',len(self.reg),'SL restriction orbits',len(rst),flush=True)
if __name__=='__main__':
    for q in (2,3,4,5): Green(q).check()
