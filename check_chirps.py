"""Exact phase, coset, incidence and adjoint checks. No numerical DFTs."""
from itertools import product
from random import Random
from collections import Counter
from algebra import Field
from stages import GL, vmat


def chirp(h, x):
    """Exponent in units of 1/(2h). Odd h uses 2^-1 in Z/h."""
    if h == 1:
        return 0
    coefficient = 2 * pow(2, -1, h) if h % 2 else 1
    return coefficient * x * x % (2*h)


def phases():
    for h in (*range(1, 81), 100, 124, 127, 128, 242, 255, 256):
        for x in range(-h, h+1):
            assert chirp(h, x+h) == chirp(h, x)
        for x, y in product(range(h), repeat=2):
            z = chirp(h, x)+chirp(h, y)-chirp(h, (x-y) % h)
            assert (z-2*x*y) % (2*h) == 0
        if not h % 2:
            # Incorrectly halving an exponent in the residue ring fails.
            wrong = lambda a: 2*((a*a)//2)
            assert (2*wrong(1)-wrong(0)-2) % (2*h)
    for p, m in [(2, 7), (3, 4), (5, 3), (7, 2), (11, 2)]:
        X = list(product(range(p), repeat=m))
        R = {x: sum(chirp(p,i) for i in x) % (2*p) for x in X}
        for x, y in product(X, repeat=2):
            diff = tuple((i-j) % p for i,j in zip(x,y))
            dot = sum(i*j for i,j in zip(x,y))
            assert (R[x]+R[y]-R[diff]-2*dot) % (2*p) == 0
            if p == 2:
                assert R[x] == sum(x) % 4
    print('Chirps: cyclic (both parities, wraparound), additive prime powers and negative controls passed')


def cosets(q):
    F = Field(q)
    group = set(GL(F,2))
    assert len(group) == (q*q-1)*(q*q-q)
    for central in (False, True):
        if central:
            H = [((i,0),(0,i)) for i in F.logs]
            order, digits = q-1, [(x,) for x in range(q-1)]
        else:
            H = [vmat(F,(i,),2) for i in F.R]
            order = F.p
            digits = [(x,) if q!=4 else (x%2,x//2) for x in F.R]
        if central:
            assert all(F.mm(a,g)==F.mm(g,a) for a in H for g in group)
        phase = {g:sum(chirp(order,v) for v in d) for g,d in zip(H,digits)}
        todo = set(group)
        blocks = 0
        while todo:
            rep = next(iter(todo))
            B = [F.mm(g,rep) for g in H]
            assert len(set(B)) == len(H) and set(B)<=todo
            todo.difference_update(B)
            blocks += 1
            for i,x in enumerate(B):
                for j,y in enumerate(B):
                    relative = F.mm(x,F.inv(y))
                    dot = sum(a*b for a,b in zip(digits[i],digits[j]))
                    assert (phase[H[i]] + phase[H[j]] - phase[relative] - 2*dot) % (2*order) == 0
        # Every within-block position is occupied. Each row has exactly |H|
        # possible differences, so all the other entries have to vanish.
        assert blocks*len(H) == len(group)
        print('GL2',q, 'central' if central else 'additive', blocks, 'blocks of',len(H))


def centered(q):
    F = Field(q)
    for m in (1,2,3):
        points = list(product(F.R,repeat=m))
        lines = [v for v in points if any(v) and next(a for a in v if a)==1]
        for x in points:
            # Translation reduces every pair to its difference x.
            coincidences = sum(F.add(F.M[i][j] for i,j in zip(x,v))==0 for v in lines)
            assert q*coincidences-len(lines) == q**m*(not any(x))-1
        assert (q-1)*len(lines)==q**m-1
    print('Centered Gram identity, q =',q)


def adjoints():
    # Gaussian integers as pairs. A reverse accumulator stores all scaled
    # contributions, including repeated readouts and cancelled parents.
    r = Random(711)
    def prod(x,y):
        a,b=x
        c,d=y
        return a*c-b*d,a*d+b*c
    def dot(x,y):
        z = [prod(i,j) for i,j in zip(x,y)]
        return tuple(map(sum,zip(*z)))
    def bar(c):
        return c[0],-c[1]
    def randc():
        return r.randrange(-2,3),r.randrange(-2,3)
    for n in range(2,15):
        for size in (0,1,7,31):
            G = [[(r.randrange(n+i),randc()) for _ in range(2)] for i in range(size)]
            out = [(r.randrange(n+size),randc()) for _ in range(n)]
            out[-1]=(out[0][0],(0,0))
            x,y = [randc() for _ in range(n)],[randc() for _ in range(n)]
            v=x.copy()
            for g in G:
                v.append(dot([v[u] for u,c in g],[c for u,c in g]))
            z=[prod(c,v[u]) for u,c in out]
            incoming=[[] for _ in v]
            for (u,c),b in zip(out,y):
                if c!=(0,0):
                    incoming[u].append(prod(bar(c),b))
            cost=0
            for i in reversed(range(n+size)):
                a=incoming[i]
                cost+=max(0,len(a)-1)
                w=tuple(map(sum,zip(*a))) if a else (0,0)
                if i>=n:
                    if a:
                        for u,c in G[i-n]:
                            incoming[u].append(prod(bar(c),w))
                else:
                    v[i]=w
            assert cost<=size+n
            assert dot(list(map(bar,z)),y)==dot(list(map(bar,x)),v[:n])
    print('Weighted adjoint and gate-count tests passed')


if __name__=='__main__':
    phases()
    adjoints()
    for q in (2,3,4,5,7):
        cosets(q)
        centered(q)
