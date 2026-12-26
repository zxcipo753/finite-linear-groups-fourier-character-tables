"""Recover small SL2 character tables from class multiplication, then fold and repair."""
from collections import defaultdict
from itertools import product
from math import gcd, isqrt
from random import Random
from algebra import Field, extension, splitter


def eigenrow(T, t, p):
    """Left eigenvector with value one on the identity class, for a simple eigenvalue."""
    n = len(T)
    M = [[(T[j][i]-t*(j == i)) % p for j in range(n)] for i in range(n)]
    piv = []
    for j in range(n):
        k = next((k for k in range(len(piv), n) if M[k][j]), None)
        if k is None:
            continue
        r = len(piv)
        M[r], M[k] = M[k], M[r]
        w = pow(M[r][j], -1, p)
        M[r] = [a*w % p for a in M[r]]
        for i in range(n):
            if i != r and M[i][j]:
                M[i] = [(a-M[i][j]*b) % p for a, b in zip(M[i], M[r])]
        piv.append(j)
    if len(piv) != n-1:
        return None
    j, = set(range(n))-set(piv)
    v = [0]*n
    v[j] = 1
    for i, k in enumerate(piv):
        v[k] = -M[i][j] % p
    return [x*pow(v[0], -1, p) % p for x in v]


def orbits(perm):
    out, used = [], set()
    for i in range(len(perm)):
        if i in used:
            continue
        cur, j = [], i
        while j not in used:
            used.add(j)
            cur.append(j)
            j = perm[j]
        assert j == i
        out.append(cur)
    return out


def check(q):
    F = Field(q)
    A, S, M = F.A, F.S, F.M
    def mul(g, h):
        a, b, c, d = g
        x, y, z, w = h
        return (A[M[a][x]][M[b][z]], A[M[a][y]][M[b][w]],
                A[M[c][x]][M[d][z]], A[M[c][y]][M[d][w]])

    def inv(g):
        a, b, c, d = g
        return d, F.neg[b], F.neg[c], a

    G = [(a, b, c, d) for a, b, c, d in product(F.R, repeat=4)
         if S[M[a][d]][M[b][c]] == 1]
    N = q*(q*q-1)
    assert len(G) == N
    one = (1, 0, 0, 1)
    C, idx = [], {}
    for g in [one]+G:
        if g not in idx:
            cl = {mul(mul(h, g), inv(h)) for h in G}
            assert not (cl & idx.keys())
            idx.update({x: len(C) for x in cl})
            C.append(sorted(cl))
    size, n = list(map(len, C)), len(C)
    bar = [idx[inv(c[0])] for c in C]
    # Products of class sums in the center. Count coefficients at one representative.
    T = [[[sum(idx[mul(inv(g), z[0])] == j for g in x) for j in range(n)]
          for z in C] for x in C]
    p, primitive = splitter(N)
    rng = Random(871+q)
    for _ in range(30):
        coeff = [rng.randrange(p) for _ in C]
        matrix = [[sum(a*B[i][j] for a, B in zip(coeff, T)) % p for j in range(n)]
                  for i in range(n)]
        E = [v for t in range(p) if (v := eigenrow(matrix, t, p)) is not None]
        if len(E) == n:
            break
    assert len(E) == n
    X = []
    for v in E:
        for i, block in enumerate(T):
            for j, col in enumerate(zip(*block)):
                assert sum(a*b for a, b in zip(v, col)) % p == v[i]*v[j] % p
        norm = sum(v[i]*v[bar[i]]*pow(size[i], -1, p) for i in range(n)) % p
        d2 = N*pow(norm, -1, p) % p
        d = isqrt(d2)
        assert d*d == d2 and d
        X.append([d*a*pow(b, -1, p) % p for a, b in zip(v, size)])
    assert sum(row[0]**2 for row in X) == N
    for i, x in enumerate(X):
        for j, y in enumerate(X):
            assert sum(x[k]*y[bar[k]]*size[k] for k in range(n)) % p == N*(i == j)

    # Conjugation by diag(generator,1) generates the outer action of GL2.
    z = F.logs[1]
    def outer(g):
        a, b, c, d = g
        return a, M[z][b], M[F.I[z]][c], d
    cp = [idx[outer(c[0])] for c in C]
    rp = [X.index([x[i] for i in cp]) for x in X]
    rows, cols = orbits(rp), orbits(cp)
    assert len(rows) == len(cols)
    g = gcd(2, q-1)
    assert all(g % len(t) == 0 for t in rows+cols)
    for c in cols:
        if len(c) > 1:
            a, b, u, d = C[c[0]][0]
            assert M[A[a][d]][A[a][d]] == F.add([1]*4)
    # Compute the whole parent table independently by the two GL2 tori.
    # Store one column per (trace, determinant, scalar flag), checking actual
    # conjugacy and multiplicities. Restrict chosen scalar sectors to SL2.
    def key(h):
        a, b, c, d = h
        return A[a][d], S[M[a][d]][M[b][c]], a == d and not b and not c

    H = [h for h in product(F.R, repeat=4) if key(h)[1]]
    order = N*(q-1)
    assert len(H) == order
    def hinv(h):
        return tuple(M[F.I[key(h)[1]]][x] for x in inv(h))
    Hi = [hinv(h) for h in H]
    classes = defaultdict(set)
    for h in H:
        classes[key(h)].add(h)
    keys = list(classes)
    representatives = [min(classes[t]) for t in keys]
    for t, h in zip(keys, representatives):
        assert classes[t] == {mul(mul(u, h), v) for u, v in zip(H, Hi)}
    assert len(keys) == q*q-1
    ext, _ = extension(F, 2)
    split = [[u for u in F.Z if A[u][M[D][F.I[u]]] == tr] for tr, D, _ in keys]
    nonsplit = [[i for i, (a, _, b) in enumerate(ext) if tr == a and D == b]
                for tr, D, _ in keys]
    assert all(len(x)+len(y) == 2 for x, y in zip(split, nonsplit))
    roots = [pow(primitive, N//(q*q-1)*k, p) for k in range(q*q-1)]
    def chi(k, x):
        return roots[(q+1)*k*F.logs.index(x) % (q*q-1)]
    rows_GL = []
    def add_parent(weight, v):
        rows_GL.append((weight % (q-1), tuple(x % p for x in v)))
    for k in range(q-1):
        linear = [chi(k, D) for _, D, _ in keys]
        add_parent(k*2, linear)
        add_parent(k*2, [v*(q if t[2] else len(x)-1)
                         for v, t, x in zip(linear, keys, split)])
        for j in range(k):
            add_parent(j+k, [(q+1 if scalar else 1) *
                        sum(chi(k, u)*chi(j, M[D][F.I[u]]) for u in x)
                        for (_, D, scalar), x in zip(keys, split)])
    for k in range(q*q-1):
        if k < q*k % (q*q-1):
            add_parent(k, [(q-1 if t[2] else -1) *
                       sum(roots[k*i % (q*q-1)] for i in y)
                       for t, y in zip(keys, nonsplit)])
    assert len(rows_GL) == len(keys)
    back = [keys.index(key(hinv(h))) for h in representatives]
    sizes = [len(classes[t]) for t in keys]
    for i, (w, x) in enumerate(rows_GL):
        for j, (_, y) in enumerate(rows_GL):
            assert sum(x[k]*y[b]*v for k, (b, v) in enumerate(zip(back, sizes))) % p == (
                order*(i == j)) % p
    # Scalar quotient, one class per orbit, and weighted orthogonality.
    orbind = defaultdict(list)
    for j, h in enumerate(representatives):
        jj = [keys.index(key(tuple(M[u][v] for v in h))) for u in F.Z]
        orbind[min(jj)].append(j)
        for w, x in rows_GL:
            assert all(x[k] == x[j]*chi(w, u) % p for k, u in zip(jj, F.Z))
    pq = [x for w, x in rows_GL if w == 0]
    assert len(orbind) == len(pq)
    weights = {k: sum(sizes[i] for i in js)//(q-1) for k, js in orbind.items()}
    assert sum(weights.values()) == N
    for i, x in enumerate(pq):
        for j, y in enumerate(pq):
            assert sum(x[k]*y[back[k]]*v for k, v in weights.items()) % p == N*(i == j)
    # One prescribed extension per central character (exponents 0,...,g-1).
    pos = [keys.index(key(c[0])) for c in C]
    def restrict(wanted):
        return {tuple(x[j] for j in pos) for w, x in rows_GL if w < wanted}
    projected = [tuple(sum(X[i][j] for i in r) % p for j in range(n)) for r in rows]
    parent = restrict(g)
    assert len(set(projected)) == len(rows) and set(projected) == parent
    assert (restrict(1) != parent) == (g > 1)
    # Match by ordinary row orthogonality, independently of ordering.
    by_row = {}
    for x in parent:
        constituents = tuple(i for i, y in enumerate(X)
                             if sum(x[j]*y[bar[j]]*size[j] for j in range(n)) % p)
        by_row[constituents] = x
    assert set(by_row) == {tuple(sorted(r)) for r in rows}
    # Compare the entire repaired matrix with the independent class algebra.
    rep = [[0]*n for _ in X]
    bad = []
    for r in rows:
        for c in cols:
            value = by_row[tuple(sorted(r))][c[0]]*pow(len(r), -1, p) % p
            for i, j in product(r, c):
                rep[i][j] = value
                if value != X[i][j]:
                    bad.append((i, j))
                    assert len(r) > 1 and len(c) > 1
                    rep[i][j] = X[i][j]
    assert rep == X and bool(bad) == (g > 1)
    assert len(bad) <= 16
    # Quotient by the center, including its weighted inverse.
    Z = [x for x in G if not x[1] and not x[2] and x[0] == x[3]]
    qcols = defaultdict(int)
    for c in C:
        qcols[min(idx[mul(v, c[0])] for v in Z)] += len(c)
    keep = [x for x in X if all(x[idx[v]] == x[0] for v in Z)]
    assert len(keep) == len(qcols)
    for i, x in enumerate(keep):
        for j, y in enumerate(keep):
            assert sum(x[k]*y[bar[k]]*(h//g) for k, h in qcols.items()) % p == (N//g)*(i == j)
    # Principal series as a sum over fixed lines. Read the eigenvalue on
    # each such line without using the orbit formula or the class algebra.
    lines = [(1, t) for t in F.R]+[(0, 1)]
    root = pow(primitive, N//(q-1), p)
    def character(k, x):
        return pow(root, k*F.logs.index(x), p)
    def induced(k, mat):
        a, b, c, d = mat
        value = 0
        for x, y in lines:
            u, v = A[M[a][x]][M[b][y]], A[M[c][x]][M[d][y]]
            if M[x][v] == M[y][u]:
                value += character(k, u if x else v)
        return value % p
    found = set()
    for k in range(q-1):
        row = [induced(k, c[0]) for c in C]
        if 2*k % (q-1) == 0:
            assert row not in X
            continue
        assert row in X and (row in keep) == (k % g == 0)
        found.add(X.index(row))
        assert row[0] != 2
        for t in F.Z:
            if F.I[t] != t:
                j = idx[(t, 0, 0, F.I[t])]
                assert row[j] == (character(k, t)+character(k, F.I[t])) % p
    assert len(found) == (q-1-g)//2
    print('SL2', q, 'prime', p, 'GL,PGL,SL,PSL table orders', len(rows_GL), len(pq), n, len(keep),
          'errors before split correction', len(bad), 'free principal rows', len(found))


if __name__ == '__main__':
    for q in (3, 4, 5, 7):
        check(q)
