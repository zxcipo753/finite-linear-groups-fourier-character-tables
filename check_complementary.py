"""Control sums and vector differences of the copied, completed incidence matrix.
Only exact integer, finite-field and rational calculations. No price oracle.
"""
from itertools import product
from random import Random
from fractions import Fraction as Q
from algebra import Field, splitter


def chambers():
    # scalar positions 0,1,2,3 = UL,LL,UR,LR. Vector ports are 4,5,6,7.
    out = []
    for l, w in [(2, 1), (1, 2)]:
        sm = 0
        for a, c in product((-l, l), (-w, w)):
            scores = [a-c, -a-c, a+c, -a+c]  # twice the corner projections
            order = sorted(range(4), key=lambda i: -scores[i])
            left = order[:3]
            v = order[:2]
            if set(v) == {2, 3}:
                v[1] = order[2]
            assert sum(scores[i] for i in left) == l+w
            sm += sum(scores[i] for i in v)
            read = tuple(left+[4+i for i in v])
            check = tuple(i for i in range(8) if i not in read)
            assert len(check) == 3
            out.append((read, check))
        assert sm == 4*(l+max(l, w))
    assert len(set(out)) == 8
    return out


def decoded_words(q, d):
    F = Field(q)
    A, M = F.A, F.M
    V = list(product(F.R, repeat=d))
    def sub(x, y):
        return tuple(F.S[u][v] for u, v in zip(x, y))
    def add(x, y):
        return tuple(A[u][v] for u, v in zip(x, y))
    def times(s, v):
        return tuple(M[s][z] for z in v)
    words = []
    for i, j, k in product(F.R, repeat=3):
        s = A[i][j]
        t = F.S[s][k]
        for y, v in product(V, repeat=2):
            x = add(y, times(s or 1, v))
            words.append((i, j, k, t, x, y, v, v))
    checks = [(a, a, a, a, sub(v, u), sub(v, u), v, u)
              for a, v, u in product(F.R, V, V)]
    assert len(words) == q**(3+2*d) and len(checks) == q**(1+2*d)
    def size(L, slots):
        return len({tuple(row[j] for j in slots) for row in L})
    for read, ctr in chambers():
        assert size(words, read) == len(words)
        assert size(checks, ctr) == len(checks)
    # If both repeated vector ports are chosen, neither projection is onto.
    assert size(words, (0, 1, 2, 6, 7)) < len(words)
    assert size(checks, (3, 4, 5)) < len(checks)
    # Leaving sigma(0)=0 makes a complete scalar fiber degenerate.
    bad = [w if A[w[0]][w[1]] else w[:4]+(w[5],)+w[5:] for w in words]
    assert size(bad, (0, 1, 2, 4, 5)) < len(words)
    print('q=%d d=%d all 8 projections, %d tile and %d check words, bad readings rejected' %
          (q, d, len(words), len(checks)))


def six_transforms(q, d):
    # Sum the copied matrix entry over a,b,u in a splitting prime. All transformed
    # entries are covered using i+j, k+t and x-y. Strip the common scalar.
    F = Field(q)
    A, M, S = F.A, F.M, F.S
    p, w = splitter(F.p)
    psi = [pow(w, s % F.p, p) for s in F.R]
    V = list(product(F.R, repeat=d))
    def dot(v, u):
        return F.add(M[i][j] for i, j in zip(v, u))
    def scale(s, v):
        return tuple(M[s][x] for x in v)
    assert {A[i][j] for i, j in product(F.R, repeat=2)} == set(F.R)
    negative = 0
    for v in V:
        raw = {}
        for a, b, u in product(F.R, F.R, V):
            val = dot(u, v)
            # q times incidence, removing the constant zero-frequency block
            # and adding the frequency-one block.
            z = q*(S[a][b] == val)-1+psi[val]
            directly = sum(psi[A[M[s][S[b][a]]][M[s or 1][val]]] for s in F.R)
            assert (z-directly) % p == 0
            raw[a, b, u] = z
        for i, k in product(F.R, repeat=2):
            vv = scale(i or 1, v)
            for diff in V:
                value = sum(z * psi[S[S[M[i][a]][M[k][b]]][dot(diff, u)]]
                            for (a, b, u), z in raw.items()) % p
                assert value == q**(d+2)*(i == k and diff == vv) % p
                negative += value != q**(d+2)*(i == k and diff == scale(i, v)) % p
    assert negative == 2*(q**d-1)
    print('All six local transforms q =', q, 'd =', d, 'uncompleted errors', negative)


class ArtinSchreier:
    """F_{p^p}, X^p-X-1. Frobenius sends X to X+1, giving orbit size p."""
    def __init__(self, p):
        self.p = p
        self.q = p**p
        self.one = (1,)+(0,)*(p-1)
        self.zero = (0,)*p

    def plus(self, x, y, s=1):
        return tuple((a+s*b) % self.p for a, b in zip(x, y))

    def mul(self, x, y):
        p = self.p
        t = [0]*(2*p-1)
        for i, a in enumerate(x):
            for j, b in enumerate(y):
                t[i+j] += a*b
        for j in range(2*p-2, p-1, -1):
            t[j-p] += t[j]
            t[j-p+1] += t[j]
        return tuple(a % p for a in t[:p])

    def power(self, x, k):
        t = self.one
        while k:
            if k % 2:
                t = self.mul(t, x)
            x = self.mul(x, x)
            k //= 2
        return t


def extension(p):
    F = ArtinSchreier(p)
    X = (0, 1)+(0,)*(p-2)
    assert F.power(X, p) == F.plus(X, F.one)
    rng = Random(7301+p)
    def elt():
        return tuple(rng.randrange(p) for _ in range(p))
    def vector():
        return tuple(elt() for _ in range(2))
    def add(u, v, sign=1):
        return tuple(F.plus(a, b, sign) for a, b in zip(u, v))
    def scale(a, v):
        return tuple(F.mul(a, b) for b in v)

    zero = 0
    for step in range(112):
        i, j, k = elt(), elt(), elt()
        if step % 7 == 0:
            j = F.plus(F.zero, i, -1)
        s = F.plus(i, j)
        zero += s == F.zero
        t = F.plus(s, k, -1)
        a = s if s != F.zero else F.one
        ia = F.power(a, F.q-2)
        assert F.mul(a, ia) == F.one
        y, v = vector(), vector()
        x = add(y, scale(a, v))
        row = [i, j, k, t, x, y, v, v]
        for read, _ in chambers():
            data = [row[h] if h in read else None for h in range(8)]
            left = data[0] is not None and data[1] is not None
            known = 0 if left else 2
            control = F.plus(data[known], data[known+1])
            missing = data.index(None)
            assert missing < 4
            data[missing] = F.plus(control, data[missing ^ 1], -1)
            if data[6] is None and data[7] is None:
                data[6] = data[7] = scale(F.power(control if control != F.zero else F.one,
                                                   F.q-2), add(data[4], data[5], -1))
            else:
                data[6] = data[7] = data[6] or data[7]
                term = scale(control if control != F.zero else F.one, data[6])
                if data[4] is None:
                    data[4] = add(data[5], term)
                else:
                    data[5] = add(data[4], term, -1)
            assert data == row
    assert 0 < zero < 112
    print('q=p^p=%d, 112 joint words in 8 chambers, %d zero controls' % (F.q, zero))


def constants():
    # No floating point. tau=1/64, epsilon0=2^-12.
    assert (1+3*Q(1, 4096))**64 < 2
    assert 64**64 < 2**8*63**63   # 64 h_2(1/64) < 8
    assert (9+64*2*Q(1, 8)) < 63
    # For log2(h)>=144, l<=1/2, sqrt(1+l^2)<=9/8.
    assert Q(5, 4) < Q(9, 8)**2
    for d in (1, 2, 7, 14):
        assert Q(36*d, d+1)/(1+Q(9, 8))-1 > 3*Q(3, 2)
        assert Q(36, (d+1)*2) <= 9
        # The weaker choice l=1/sqrt(log h) does not supply this margin.
        assert Q(d, 2*(d+1)) < 3
    print('Exact entropy, residual and margin inequalities passed')


if __name__ == '__main__':
    for q, d in product((2, 3, 4, 5), (1, 2)):
        six_transforms(q, d)
        decoded_words(q, d)
    decoded_words(2, 7)
    for p in (2, 3, 5, 7):
        extension(p)
    constants()
