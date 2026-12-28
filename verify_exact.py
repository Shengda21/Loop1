"""Exact rational checks for the scalar summation and copying examples.

Only the Python standard library is used. The script enumerates all sign
configurations and asserts, in exact arithmetic,
  * A_3 = 1/15 and Pr(E) = 1/4 for the two-predecessor ring sum;
  * for L in {4, 8, 16, 32}: the table of Eq. (18) is single-valued, its
    visited-point secant gain equals L, and its free-rollout excess risk
    equals Phi(L);
  * for r = 1, ..., 5: the holding rule f_+ and the sign-flipping rule f_-
    agree on the first r loops and first differ at loop r + 1.
"""
from fractions import Fraction as Q
from itertools import product, combinations
from collections import defaultdict

def signs(n):
    return product((-1, 1), repeat=n)

def mean(v):
    return sum(v, Q(0)) / len(v)

obs = defaultdict(list)
for x, a, b, c in signs(4):
    for w, y in [((0, 0), a), ((a, b), a+b), ((a+b, b+c), a+b)]:
        obs[x, a, w].append(y)
A = mean([(y-mean(v))**2 for v in obs.values() for y in v])
assert A == Q(1, 15)
assert mean([int(a+b == b+c == 0) for x,a,b,c in signs(4)]) == Q(1, 4)
print("A3 =", A)

for L in [4, 8, 16, 32]:
    def eta(x, a):
        return Q(1, 5+2*(1 if x == a == 1 else 3)*L**2)
    def first(x, a):
        return a*(1-eta(x, a))
    def second(x, a, b):
        if b == a:
            return 2*a
        j = 0 if x == a else (3 if x == -1 else 1)
        return a*Q(2*j*L, 5+2*j*L**2)
    tab = defaultdict(dict)
    for x, a, b, c in signs(4):
        third = 4*a*eta(x, a) if b == -a and c == a else a+b
        rows = [((0, 0), first(x, a)),
                ((first(x, a), first(a, b)), second(x, a, b)),
                ((second(x, a, b), second(a, b, c)), third)]
        for w, y in rows:
            assert tab[x, a].setdefault(w, y) == y
    gain = max(abs(f-g)/Q(max(abs(i-j) for i, j in zip(u, v)))
               for t in tab.values()
               for (u, f), (v, g) in combinations(t.items(), 2))
    errors = []
    for X in signs(4):
        z = [0]*4
        for k in (1, 2, 3):
            z = [tab[X[i], X[i-1]][z[i], z[i-1]] for i in range(4)]
            errors.extend((z[i]-X[i-1]-X[i-2])**2 for i in range(4))
    gap = mean(errors)-Q(1, 3)
    phi = Q(1, 20+24*L**2)+Q(1, 60+24*L**2)
    assert gain == L and gap == phi
    print(L, gap, float(gap), float(L*L*gap))

for r in range(1, 6):
    for n in (r+2, r+3):
        for X in signs(n):
            Y = [tuple(X[i-j] for j in range(1, r+1)) for i in range(n)]
            for flip in (False, True):
                z = [(0,)*r]*n
                for k in range(1, r+3):
                    new = []
                    for i in range(n):
                        a = (X[i-1],)+z[i-1][:-1]
                        scale = 1-2*flip*abs(z[i-1][-1])
                        new.append(tuple(scale*t for t in a))
                    z = new
                    if k <= r or not flip:
                        assert z == [v[:k]+(0,)*max(0, r-k) for v in Y]
                    if k == r+1 and flip:
                        assert z == [tuple(-t for t in v) for v in Y]
    print("r, K_min =", r, r+1)
