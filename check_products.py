"""Exact product error, adjoint and time-expansion checks."""
from itertools import product
from fractions import Fraction as Q
from math import comb
from algebra import Field
from corner import rank


def tr(X):
    return list(zip(*X))


def mm(X, Y):
    cols = tr(Y)
    return [[sum(a*b for a, b in zip(row, col)) for col in cols] for row in X]


def minus(X, Y):
    return [[a-b for a, b in zip(x, y)] for x, y in zip(X, Y)]


def eye(n, c=1):
    return [[c*(i == j) for j in range(n)] for i in range(n)]


def sq(X):
    return sum(a*a for x in X for a in x)


def check_word():
    # In characteristic two no work registers are needed. Compare actual
    # products in physical coordinates after a rank-one dense perturbation.
    F = Field(4)
    q, A, M = F.q, F.A, F.M
    V = list(product(F.R, repeat=2))
    labels = list(product(F.R, V))
    h = len(labels)
    def psi(x):
        return (-1)**(x % 2)
    def dot(x, y):
        return A[M[x[0]][y[0]]][M[x[1]][y[1]]]
    def phase(x):
        return psi(F.mul(*x))
    # q^2 R': scalar Fourier inversion after replacing the zero block by I.
    R = [[q*(A[a][b] == dot(u, v))-1+q*(u == v) for b, v in labels] for a, u in labels]
    assert mm(tr(R), R) == eye(h, q**4)
    dual = [next(x for x in F.R if all(psi(M[a][M[s][s]]) == psi(M[x][s]) for s in F.R))
            for a in F.R]
    assert dual != [M[a][a] for a in F.R]
    perm = [labels.index((dual[a], u)) for a, u in labels]
    signs = [phase(u) for a, u in labels]
    def word(B, wrong=False):
        # Frobenius is an involution in F4. Synthetic scaling = B^* B_Frob.
        shifted = [[B[i][j] for j in perm] for i in perm]
        P = mm(B if wrong else tr(B), shifted)
        W = mm(P, B)
        mat = mm(tr(W), [[s*v for v in r] for s, r in zip(signs, W)])
        return [[signs[i]*signs[j]*v for j, v in enumerate(row)] for i, row in enumerate(mat)]
    target = [[int(a == b)*psi(dot(u, v[::-1])) for b, v in labels] for a, u in labels]
    exact = word(R)
    # At zero frequency the word is diagonal, and the other blocks give the target/q.
    expected = [[(q*(a == b)-1)*psi(dot(u, v[::-1]))+q*int(u == v)*phase(u)
                 for b, v in labels] for a, u in labels]
    # Expected is q^2 times the physical word.
    assert exact == [[x*q**10 for x in row] for row in expected]
    assert mm(tr(exact), exact) == eye(h, q**24)
    delta = minus(exact, [[x*q**11 for x in row] for row in target])
    assert 0 < rank(delta, 1009) <= h//q
    # Perturb by an outer product that mixes scalar frequencies. B is not orthogonal.
    K = 4096
    B = [[K*x+(1+i % 3)*(j % 5-2) for j, x in enumerate(row)] for i, row in enumerate(R)]
    assert mm(tr(B), B) != eye(h, (K*q*q)**2)
    got = word(B)
    err = minus(got, [[K**6*x for x in row] for row in exact])
    assert 0 < rank(err, 1009) <= 6
    eps2 = Q(sq(minus(B, [[K*x for x in row] for row in R])), (K*q*q)**2)
    assert eps2 < Q(1, 64**2)
    bound = 6**2*(1+Q(1, 64))**10*eps2
    assert Q(sq(err), (K*q*q)**12) <= bound
    assert word(B, True) != got
    # Exact row-block overlap including off-diagonal leakage.
    def overlap(H):
        total = Q(0)
        for a in F.R:
            ii = [i for i, (b, _) in enumerate(labels) if b == a]
            cross = sum(sum(x*y for x, y in zip(H[i], target[i])) for i in ii)
            den = sum(sq([H[i]]) for i in ii)
            if den:
                total += Q(cross*cross, den*q*q*len(ii))
        return total/q
    mix = [[2*x+target[(i+q*q) % h][j] for j, x in enumerate(row)]
           for i, row in enumerate(target)]
    assert overlap(mix) == Q(4, 5) and overlap(target) == 1
    assert Q(sq(minus(mix, [[2*x for x in r] for r in target])), 4*q*q*h) == Q(1, 4)
    print('Six-factor word on F4, rank-one dense error, adjoints, 4/5 overlap with leakage passed')


def time_expansion(j):
    # A binary circuit of partial sums. The transfer is lower triangular.
    # Both R=I+shift and the nilpotent truncation use the standard time basis.
    p = 1009
    n = 3*j+2
    s = n-1
    R = [[int(i == k or i == k+1) for k in range(j)] for i in range(j)]
    V = [[comb(k, i) for k in range(j)] for i in range(j)]
    Vi = [[(-1)**(k-i)*comb(k, i) if i <= k else 0 for k in range(j)] for i in range(j)]
    assert mm(V, Vi) == eye(j)
    J = minus(R, eye(j))
    T = mm(mm(V, J), Vi)
    assert rank(minus(R, T), p) == 1
    def transfer(S):
        out = [row[:] for row in eye(n*j)[:j]]
        for k in range(1, n):
            nxt = [row[:] for row in out[-j:]]
            for i in range(j):
                nxt[i][k*j+i] += 1
            out.extend(mm(S, nxt))
        return out
    X, Y = transfer(R), transfer(T)
    r = rank(minus(X, Y), p)
    assert 0 < r <= s
    assert max(sum(x != 0 for x in row) for row in Y) <= j*2**(j-1)
    # After conjugation by diag(1,t,...,t^(j-1)), the t^0 term is I_j x M.
    for i, row in enumerate(X):
        for k, x in enumerate(row):
            if i % j < k % j:
                assert x == 0
            if i % j == k % j:
                assert x == (i//j >= k//j)
    # Using the ordinary shift instead of the conjugated one loses the rank bound.
    if j > 1:
        assert rank(minus(X, transfer(J)), p) > s
    print('Time copies', j, 'rank cost', r, 'states', s)


if __name__ == '__main__':
    check_word()
    for j in range(1, 6):
        time_expansion(j)
