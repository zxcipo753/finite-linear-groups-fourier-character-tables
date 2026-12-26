"""Projective masking with exact counts, integer Gram products and rational variance."""
from fractions import Fraction as Q
from itertools import product
from math import gcd, prod
from algebra import Field, extension


def projective(q, m):
    for j in range(m):
        for tail in product(range(q), repeat=m-1-j):
            yield (0,)*j+(1,)+tail


def small(F, powers, degree, common):
    q, A, S, M = F.q, F.A, F.S, F.M
    points = list(projective(q, 4))
    P = len(points)
    def det(t):
        a, b, c, d = t
        return S[M[a][d]][M[b][c]]
    def normalize(t):
        r = F.I[next(i for i in t if i)]
        return tuple(M[r][x] for x in t)
    def pair(x, y):
        # Coordinates on the dual already encode Y^t.
        return A[A[M[x[0]][y[0]]][M[x[1]][y[1]]]][A[M[x[2]][y[2]]][M[x[3]][y[3]]]]
    good = [det(x) in powers for x in points]
    selected = sum(1 << i for i, g in enumerate(good) if g)
    tr0 = sum(ok and A[x[0]][x[3]] == 0 for x, ok in zip(points, good))
    bits = lambda x: bin(x).count('1')
    rows = [sum(1 << i for i, y in enumerate(points) if pair(x, y) == 0) for x in points]
    assert all(bits(r) == degree for r in rows)
    assert all(bits(r & selected) == tr0 for r, ok in zip(rows, good) if ok)
    # Two unrelated sets with unequal densities, using only raw incidence.
    for m, n in [(P//3, 2*P//3), (P//4, P//2), (P-2, P-1)]:
        first = (1 << n)-1
        count = sum(bits(r & first) for r in rows[:m])
        a, b = Q(m, P), Q(n, P)
        mu = Q(count, degree*P)
        assert 0 < mu and mu != a*b
        assert (mu-a*b)**2 * Q(degree**2, q**2) <= a*(1-a)*b*(1-b)
    for i, r in enumerate(rows):
        for j, t in enumerate(rows):
            gram = bits(r & t)
            assert gram == (degree if i == j else common)
            # Center the raw 0/1 matrix before dividing by q^(d/2).
            assert P*gram-degree**2 == q**2*(P*(i == j)-1)
    lifts = {}
    for i, x in enumerate(points):
        if good[i]:
            lifts[i] = [tuple(M[z][v] for v in x) for z in F.Z if M[det(x)][M[z][z]] == 1]
            assert len(lifts[i]) == gcd(q-1, 2)
            assert normalize(lifts[i][0]) == x
        else:
            assert all(M[det(x)][M[z][z]] != 1 for z in F.Z)
    # Actual trace products of determinant-one lifts, transposing the dual label.
    for i, xs in lifts.items():
        a, b, c, d = xs[0]
        for j, ys in lifts.items():
            e, f, g, h = ys[-1]
            t = F.mm(((a, b), (c, d)), ((e, g), (f, h)))
            assert (A[t[0][0]][t[1][1]] == 0) == bool(rows[i] & (1 << j))
    # A shear in the primal coordinates and its inverse transpose on the dual.
    index = {x: i for i, x in enumerate(points)}
    wrong = 0
    for z in (1, 2):
        left = [index[normalize((A[a][M[z][b]], b, c, d))] for a, b, c, d in points]
        right = [index[normalize((a, S[b][M[z][a]], c, d))] for a, b, c, d in points]
        assert len(set(left)) == len(set(right)) == P
        assert any(good[i] != good[j] for i, j in enumerate(left))
        for i, r in enumerate(rows):
            u = rows[left[i]]
            for j in range(P):
                x = (r >> j) & 1
                assert x == (u >> right[j]) & 1
                wrong += x != (u >> left[j]) & 1
    assert wrong > 0
    return P, sum(good), tr0, wrong


def large(F, powers, degree, common):
    """Enumerate *all* projective 3x3 points. Count Gram entries for tr and tr+X12."""
    A, S, M = F.A, F.S, F.M
    total = masked = tr0 = g1 = g2 = both = 0
    # Expand the determinant down the first row. The two linear forms are
    # independent, so this tests a diagonal and an off-diagonal Gram entry.
    for a, b, c, d, e, f, g, h, i in projective(F.q, 9):
        t = A[A[a][e]][i]
        t2 = A[t][b]
        g1 += t == 0
        g2 += t2 == 0
        both += t == 0 and t2 == 0
        D = A[S[M[a][S[M[e][i]][M[f][h]]]][M[b][S[M[d][i]][M[f][g]]]]][M[c][S[M[d][h]][M[e][g]]]]
        total += 1
        if D in powers:
            masked += 1
            tr0 += t == 0
    assert g1 == g2 == degree and both == common
    return total, masked, tr0, None


def check(n, q):
    F = Field(q)
    d = n*n-2
    P = (q**(d+2)-1)//(q-1)
    degree = (q**(d+1)-1)//(q-1)
    common = (q**d-1)//(q-1)
    index = gcd(n, q-1)
    powers = {F.mul(*([t]*n)) for t in F.Z}
    assert index > 1 and len(powers)*index == q-1
    total, count, tr0, wrong = (small if n == 2 else large)(F, powers, degree, common)
    assert total == P and count == prod(q**n-q**i for i in range(n))//((q-1)*index)
    assert degree-common == q**d and P*common-degree**2 == -q**d
    alpha = Q(count, P)
    formula = prod(1-Q(1, q**j) for j in range(1, n+1))/((1-Q(1, q**(d+2)))*index)
    assert alpha == formula
    assert alpha != prod(1-Q(1, q**j) for j in range(1, n))/index
    # For masked rows the product permutes PSL, giving the tr0 count.
    kappa = Q(count*tr0, P*degree)
    other = Q(count*(count-tr0), P*(P-degree))
    lam2 = Q(degree**2, q**d)
    assert kappa > 0 and (kappa-alpha**2)**2*lam2 <= (alpha*(1-alpha))**2
    assert kappa != other    # E[D A_0 E] = kappa A_0 would be incorrect.
    # Two orbits of pairs. Compute the mean-square error of centered sampling
    # around its own mean, and the squared bias of that mean from raw A.
    variance = bias = 0
    for flag, prob, mult in [(1, kappa, P*degree), (0, other, P*(P-degree))]:
        v = Q(flag)-Q(degree, P)
        variance += Q(mult, q**d)*prob*(1-prob)*v*v
        bias += Q(mult, q**d)*(prob*v/kappa-flag)**2
    assert 0 < variance <= P-1 and 0 < bias <= lam2/kappa**2
    assert (variance/(17*kappa**2)+bias) <= (Q(P, 17)+lam2)/kappa**2
    print('n=%d q=%d points=%d retained=%d tr0=%d kappa=%s wrong-dual=%s' %
          (n, q, P, count, tr0, kappa, wrong if wrong else 'not sampled'))


def plane(q):
    # The projective plane as a cyclic sum kernel via the cubic trace.
    F = Field(q)
    P = q*q+q+1
    values, _ = extension(F, 3)
    support = {i for i, (trace, _, _) in enumerate(values) if not trace}
    assert all((i % P in support) == (i in support) for i in range(q**3-1))
    lines = [{j for j in range(P) if (i+j) % P in support} for i in range(P)]
    assert all(len(x & y) == 1+q*(i == j) for i, x in enumerate(lines)
               for j, y in enumerate(lines))
    assert any((i+j) % P in support and (i-j) % P not in support
               for i, j in product(range(P), repeat=2))
    m, n = P//2, 2*P//3
    k = sum(len(r & set(range(n))) for r in lines[:m])
    a, b, mu = Q(m, P), Q(n, P), Q(k, P*(q+1))
    assert mu > 0 and (mu-a*b)**2 * Q((q+1)**2, q) <= a*(1-a)*b*(1-b)
    print('Plane', q, 'Singer sum kernel and unequal masks, order', P)


if __name__ == '__main__':
    for q in (2, 3, 4, 5, 7):
        plane(q)
    for pair in [(2, 3), (2, 5), (2, 7), (3, 4), (3, 7)]:
        check(*pair)
