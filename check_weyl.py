"""Recover full Fourier matrices from translated regular orbit sums, over splitting primes."""
from itertools import permutations, product
from collections import Counter
from algebra import splitter


def test(m, r, z, allow_stabilizers=False):
    # A = determinant-one split torus of SL_{r+1}, divided by central C_z.
    assert m % z == (r+1) % z == 0
    p, root = splitter(m)
    roots = [pow(root, k, p) for k in range(m)]
    W = list(permutations(range(r+1)))

    def norm(t):
        return min(tuple((a+j*m//z) % m for a in t) for j in range(z))
    def dual(t):
        return tuple((a-t[-1]) % m for a in t)
    def add(t, u):
        return tuple((a+b) % m for a, b in zip(t, u))
    def power(t, k):
        return tuple(k*a % m for a in t)
    def act(t, w):
        return tuple(t[i] for i in w)
    def ev(b, x):
        return roots[sum(i*j for i, j in zip(b, x)) % m]

    ground = list(product(range(m), repeat=r))
    A = sorted({norm(t+((-sum(t)) % m,)) for t in ground})
    B = [t+(0,) for t in ground if sum(t) % z == 0]
    assert len(A) == len(B) == m**r//z
    orbit = {x: Counter(norm(act(x, w)) for w in W) for x in A}
    D = [b for b in B if len({dual(act(b, w)) for w in W}) == len(W)]
    C = [x for x in A if allow_stabilizers or
         (len(set(x)) == r+1 and len(orbit[x]) == len(W))]
    if r == 1:
        gen = [(z, 0)]
    else:
        assert r == 2
        gen = [(1, m-1, 0), (0, z % m, 0)]
    assert len({tuple(ev(b, x) for b in gen) for x in A}) == len(A)
    zero = (0,)*(r+1)
    gamma = {zero}
    for j in range(len(W)-1):
        gamma |= {add(a, b) for a in gamma for b in gen}
    B0 = {b for b in B if all(add(b, t) in D for t in gamma)}
    assert B0 and len(B0) < len(D) < len(B)
    # Only the allowed entries of S are used.
    S = {(b, x): sum(h*ev(b, y) for y, h in orbit[x].items()) % p
         for b in D for x in C}
    assert len(S) == len(D)*len(C)
    wrong = bad_den = 0
    R = {}
    for x in C:
        stabilizer = orbit[x][x]
        coeff = {zero: pow(stabilizer, -1, p)}
        for y in orbit[x]:
            if x == y:
                continue
            g = next(t for t in gen if ev(t, x) != ev(t, y))
            inv = pow(ev(g, x)-ev(g, y), -1, p)
            new = Counter()
            for b, c in coeff.items():
                new[add(b, g)] += c*inv
                new[b] -= c*inv*ev(g, y)
            coeff = {k: v % p for k, v in new.items() if v % p}
        assert set(coeff) <= gamma
        for y in orbit[x]:
            dot = sum(c*ev(b, y) for b, c in coeff.items()) % p
            assert dot*stabilizer % p == (x == y)
        for b in B0:
            f = sum(c*S[add(b, t), x] for t, c in coeff.items()) % p
            assert f == ev(b, x)
            R[b, x] = f
            wrong += sum(c*S[b, x] for c in coeff.values()) % p != f
            bad_den += f*stabilizer % p != f
    assert wrong > 0 and bool(bad_den) == allow_stabilizers

    def cover(all_labels, good, reduce):
        # Greedy translates for these specific small examples.
        out = {}
        steps = 0
        while len(out) != len(all_labels):
            rest = [a for a in all_labels if a not in out]
            t = max(all_labels, key=lambda j: sum(reduce(add(x, j)) in good for x in rest))
            for x in rest:
                y = reduce(add(x, t))
                if y in good:
                    out[x] = t, y
            steps += 1
        return out, steps
    rows, u = cover(B, B0, dual)
    cols, v = cover(A, set(C), norm)
    bad_shift = 0
    for b, (xi, new_b) in rows.items():
        for x, (t, new_x) in cols.items():
            phase = ev(b, t)*ev(xi, x)*ev(xi, t) % p
            val = R[new_b, new_x]
            assert val*pow(phase, -1, p) % p == ev(b, x)
            bad_shift += val != ev(b, x)
    assert bad_shift
    print('Weyl A%d, q=%d, central %d, order=%d, original=%dx%d, B0=%d, covers=%dx%d,'
          ' missing shifts / stabilizer / phase mismatches=%d,%d,%d' %
          (r, m+1, z, len(A), len(D), len(C), len(B0), u, v, wrong, bad_den, bad_shift))


def cover_rank_two():
    # q=487, A = split torus of SL3 / center. Subtract the last
    # coordinate. A and its dual each become {(u,v): u+v=0 mod 3}.
    m = 486
    assert all((m+1) % j for j in range(2, 23))
    ground = {(u, v) for u in range(m) for v in range((-u) % 3, m, 3)}
    assert len(ground) == m*m//3
    assert {((2*u+v) % m, (u+2*v) % m)
            for u, v in product(range(m), repeat=2)} == ground
    # Test freeness from all permutations, also detecting the order-three stabilizers.
    def free(u, v):
        return len({((x-z) % m, (y-z) % m)
                    for x, y, z in permutations((u, v, 0))}) == 6
    bad = {t for t in ground if not free(*t)}
    # Generators (1,-1), (0,3) of the dual. A monomial has degree at most five.
    shifted_bad = {((u-a) % m, (v+a-3*b) % m)
                   for u, v in bad for a in range(6) for b in range(6-a)}
    assert (len(bad), len(shifted_bad)) == (486, 7005)
    for exc in [bad, shifted_bad]:
        misses = [{((u-30*k) % m, (v-102*k) % m) for u, v in exc}
                  for k in range(3)]
        assert all(s <= ground for s in misses)
        assert all(misses[i] & misses[j] for i in range(3) for j in range(i))
        assert not set.intersection(*misses)
    print('Weyl A2, q=487, order=78732: three translates suffice on both sides,'
          ' each of the three pairs misses labels')


if __name__ == '__main__':
    cover_rank_two()
    test(16, 1, 1)
    test(24, 1, 2, True)
    test(30, 2, 3)
    test(18, 2, 1)
