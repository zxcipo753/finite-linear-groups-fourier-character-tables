"""Two sides of the transpose identity and scalar orbits of actual Green tables."""
from itertools import permutations, product
from algebra import Green
from check_chirps import chirp


# Use exact Gaussian integers. In the product of the two normalized matrices
# the square roots cancel, leaving the integer d_pi after multiplication by N.
def mul(z, w):
    a, b = z
    c, d = w
    return a*c-b*d, a*d+b*c


def nonunitary():
    G = list(product(range(4), permutations(range(3))))
    unit = (1, 0)
    fourth = [unit, (0, 1), (-1, 0), (0, -1)]
    inv = [G.index(((-k) % 4, tuple(g.index(i) for i in range(3)))) for k, g in G]
    dims = [1, 1, 2, 2, 2, 2]*4
    swap = [6*l+j for l in range(4) for j in (0, 1, 2, 4, 3, 5)]
    cols = []
    for k, g in G:
        # In the sum-zero subspace use e0-e2,e1-e2, then shear by [[1,t],[0,1]].
        sign = (-1)**sum(g[i] > g[j] for i in range(3) for j in range(i+1, 3))
        a, b, c, d = ((g[j] == i)-(g[2] == i) for i in (0, 1) for j in (0, 1))
        col = []
        for l in range(4):
            t = l+2
            block = (1, sign, a-t*c, b+t*(a-d)-t*t*c, c, d+t*c)
            col.extend(mul(fourth[k*l % 4], (v, 0)) for v in block)
        cols.append(col)
    N = len(G)
    assert any(sum(a*a+b*b for (a, b) in row[2:6]) != 2 for row in cols)

    def contract(row, col, weights):
        re = im = 0
        for u, v, t in zip(row, col, weights):
            x, y = mul(u, v)
            re += t*x
            im += t*y
        return re, im

    # V is the permuted transpose without its normalizing diagonal.
    V = [[cols[j][i] for i in swap] for j in inv]
    I = [[(N*(i == j), 0) for j in range(N)] for i in range(N)]
    def left(A):
        return [[contract(r, c, dims) for c in cols] for r in A]
    assert left(V) == I
    # For the other product the normalization is sqrt(d_i d_j) / N.
    for i, r in enumerate(zip(*cols)):
        for j, c in enumerate(zip(*V)):
            assert contract(r, c, [1]*N) == (N*(i == j)//dims[i], 0)
    bad = [[cols[j][i] for i in swap] for j in range(N)]
    adj = [[(x, -y) for x, y in col] for col in cols]
    assert all(left(wrong) != I for wrong in (bad, [cols[j] for j in inv], adj))
    print('S3 x C4: both inverse products in Z[i], rejected no inversion, no swap and adjoint')


def green_center(q):
    G = Green(q)
    P, F, X = G.P, G.F, G.reps
    h, m = q-1, len(X)
    base = next(a for a in range(1, P) if a*a % P == pow(G.w, G.L//h, P)
                and pow(a, h, P) == P-1)
    assert pow(base, h, P) == P-1
    def rho(u):
        return pow(base, chirp(h, u), P)

    def act(col, z):
        (tr, u, det), j = G.classlist[col]
        return G.idx[(F.mul(z, tr), F.mul(z, z, u), F.mul(z, z, z, det)), j]

    unit = G.classify(F.one)
    perm = [[act(c, z) for c in range(m)] for z in F.logs]
    freq = [[row[z[unit]]*pow(row[unit], -1, P) % P for z in perm] for row in X]
    for row, weights in zip(X, freq):
        for w, z in zip(weights, perm):
            assert all(row[k] == w*v % P for k, v in zip(z, row))

    good = {i for i, ((tr, _, _), _) in enumerate(G.classlist) if tr}
    assert len({G.classlist[i][0] for i in good}) == (q-1)**2*q
    orbits = []
    while good:
        i = min(good)
        orb = [z[i] for z in perm]
        assert len(set(orb)) == h and set(orb) <= good
        orbits.append(orb)
        good.difference_update(orb)
    order = [c for orb in orbits for c in orb]
    # W X* over the splitting prime is computed by column inversion.
    def inverse_column(c):
        (tr, u, det), j = G.classlist[c]
        t = F.I[det]
        return G.idx[(F.mul(u, t), F.mul(tr, t), t), j]
    V = [[G.sizes[c]*pow(G.N, -1, P)*row[inverse_column(c)] % P
          for row in X] for c in order]
    cols = list(zip(*X))
    diag = [sum(v*pow(rho(x), -1, P) for x, v in enumerate(w)) % P for w in freq]
    wrong = omitted = 0
    for i, row in enumerate(V):
        r = [x*d % P for x, d in zip(row, diag)]
        for j, c in enumerate(order):
            v = sum(x*y for x, y in zip(r, cols[c])) % P
            expect = (i//h == j//h)*pow(base, 2*(i % h)*(j % h), P)
            assert v*rho(i % h)*rho(j % h) % P == expect
            wrong += v*rho(i % h) % P != expect
            omitted += (diag[0]*(i == j) * rho(i % h)*rho(j % h)) % P != expect
    assert wrong and omitted
    print('GL3', q, 'free trace orbits', len(orbits), 'of size', h,
          'wrong endpoint / scalar multiplier mismatches', wrong, omitted)


if __name__ == '__main__':
    nonunitary()
    for q in (3, 4, 5):
        green_center(q)
