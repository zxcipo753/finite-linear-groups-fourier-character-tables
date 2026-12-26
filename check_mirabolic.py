"""Independent finite checks for Sections 6-7. No imports from the draft.
Schur labels use one-row generic. LR multiplication is by tableaux, restriction
is by horizontal-strip removal. The two orbit decompositions are checked
separately by dimension and jointly against ordinary induction followed by
restriction. This is not a construction of the change-of-basis matrices.
"""
from functools import lru_cache
from collections import Counter
from itertools import product
from math import prod
from fractions import Fraction
cache=lru_cache(None)

@cache
def partitions(n,cap=None):
    if n==0:return [()]
    return [(i,)+p for i in range(1,min(cap or n,n)+1) for p in partitions(n-i,i)]

@cache
def lr(l,m):
    if not m:return [(l,1)]
    if not l:return [(m,1)]
    def coeff(nu):
        if len(l)>len(nu) or any(x>y for x,y in zip(l,nu)):return 0
        boxes=[(i,j) for i,ln in enumerate(nu) for j in reversed(range(l[i] if i<len(l) else 0,ln))]
        words={};cnt=[0]*len(m)
        def fill(k):
            if k==len(boxes):return 1
            i,j=boxes[k];a=words.get((i-1,j),-1)+1;b=words.get((i,j+1),len(m)-1)
            ans=0
            for t in range(a,b+1):
                if cnt[t]==m[t] or (t and cnt[t]==cnt[t-1]):continue
                cnt[t]+=1;words[i,j]=t;ans+=fill(k+1);cnt[t]-=1;del words[i,j]
            return ans
        return fill(0)
    return [(x,r) for x in partitions(sum(l)+sum(m)) if (r:=coeff(x))]

@cache
def mul(u,v):
    x,y=dict(u),dict(v)
    result=Counter({():1})
    for t in sorted(x.keys()|y.keys()):
        result=Counter({z+((t,w),):m*d for z,m in result.items() for w,d in lr(x.get(t,()),y.get(t,()))})
    return result

@cache
def deriv(u):
    out=[()]
    for t,l in u:
        shorter=[tuple(x for x in vec if x) for vec in product(*(range(a,b+1) for a,b in zip(l[1:]+(0,),l)))]
        out=[x+(((t,w),) if w else ()) for x in out for w in shorter]
    assert len(set(out))==len(out) and u in out
    return out

@cache
def size(u):return sum(t[0]*sum(p) for t,p in u)

@cache
def degree(u,q):
    d=prod(q**i-1 for i in range(1,size(u)+1));den=1
    for (h,k),p in u:
        for i,l in enumerate(p):
            d*=q**(h*l*(l-1)//2)
            for j in range(l):den*=q**(h*(l-j+sum(z>j for z in p[i+1:])))-1
    assert d%den==0
    return d//den

def all_labels(q,n):
    L=[[()]]+[[] for _ in range(n)]
    for h in range(1,n+1):
        mod=q**h-1
        for k in range(mod):
            orb={k*q**i%mod for i in range(h)}
            if len(orb)!=h or min(orb)!=k:continue
            for v in range(n,h-1,-1):
                L[v].extend(u+(((h,k),p),) for m in range(1,v//h+1) for u in L[v-h*m] for p in partitions(m))
    return L

def test(q,n):
    L=all_labels(q,n)
    def paths(s,k):return prod(q**i-1 for i in range(k+1,s))
    def gp(s):return prod(q**s-q**i for i in range(s))
    def gauss(s,a):return gp(s)//(gp(a)*gp(s-a)*q**(a*(s-a)))
    def pdim(s,p):return sum(m*degree(u,q)*paths(s,size(u)) for u,m in p.items())
    pairs=0;peak=0;ratio=0
    for s in range(1,n+1):
        assert sum(degree(u,q)**2 for u in L[s])==gp(s)
        loads=Counter()
        for u in L[s]:
            cen=sum(k*sum(w) for (h,k),w in u)%(q-1)
            ds=Counter(v for v in deriv(u) if v!=u)
            assert pdim(s,ds)==degree(u,q)
            for v in ds:loads[cen,v]+=1
        ratio=max(ratio,max(Fraction(m,q**(s-size(v)-1)) for (cen,v),m in loads.items()))
        for a in range(1,s):
            c=s-a
            first=gauss(s-1,a)
            second=q**c*gauss(s-1,a-1)
            assert first+second==gauss(s,a)
            inside=gauss(s-2,a) if a<=s-2 else 0
            assert (q**(s-1)-1)*inside==first*(q**(c-1)-1)
            for j in (a,c):
                if j>1:
                    dim=(j-1)*j//2
                    assert q**dim+(q**(j-1)-1)*q*q**(dim-1)==q**(dim+j-1)
            for x,y in product(L[a],L[c]):
                pairs+=1
                straight=Counter()
                for u,m in mul(x,y).items():
                    for t in deriv(u):
                        if t!=u:straight[t]+=m
                P=Counter();Q=Counter()
                for v in deriv(y):
                    if v!=y:P.update(mul(x,v))
                    for u in deriv(x):
                        if u!=x:Q.update(mul(u,v))
                assert P+Q==straight
                peak=max(peak,max(straight.values()))
                assert pdim(s,P)==first*degree(x,q)*degree(y,q)
                assert pdim(s,Q)==second*degree(x,q)*degree(y,q)
    print('q=%d s<=%d labels by size=%s ordered pairs=%d max fixed-pair P multiplicity=%d max sector load / q^(s-k-1)=%s'%(q,n,list(map(len,L)),pairs,peak,ratio),flush=True)

    return pairs

if __name__=='__main__':
    counts=[test(*args) for args in [(2,8),(3,7),(4,6),(5,5),(7,4)]]
    assert sum(counts)==56408
