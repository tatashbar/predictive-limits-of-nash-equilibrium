"""Theorem 18 (exact deadline risk, formula (2)) and the lemmas of Section 22.

Part A: the binomial lemmas of Section 22: the nonnegative signs of D_s(l) form an initial
        segment; h_s <= h_(s+1) <= h_(s+2) <= h_s + 1 (s < 300); Pascal's identity, the
        two-step identity for D_(s+2)(l+1) and the monotonicity of 2^-s S_s(l) (s < 60).
Part B: formula (2) against an independent adaptive recursion on the abstract record
        model (untouched site, single read, double read) for every m <= 10, r <= m and
        k <= 2m; M_2m = 2^r; M_k is nonincreasing in k; the values M_k for (m, r) = (4, 2),
        (6, 3), (8, 4) are printed.
Exact integer and rational arithmetic. Standard library only.

Run from the repository root:  python3 -I -B code/deadline/deadline_formula.py
"""
from fractions import Fraction
from functools import lru_cache
from math import comb

ok = True


@lru_cache(maxsize=None)
def S(s, l):
    if l < 0:
        return 0
    if l == 0:
        return 1
    return S(s, l - 1) + (comb(s, l) if l <= s else 0)


def D(s, l):
    if l < 0:
        return 0
    c = comb(s, l) if 0 <= l <= s else 0
    return c - S(s, l - 1)


@lru_cache(maxsize=None)
def h(s):
    return max(l for l in range(0, s + 2) if D(s, l) >= 0)


# ---------------- Part A ----------------
import sys
sys.setrecursionlimit(10000)
SMAX = 300
for s in range(0, SMAX):
    signs = [D(s, l) >= 0 for l in range(0, s + 2)]
    # nonnegative signs form an initial segment
    first_neg = signs.index(False) if False in signs else len(signs)
    if any(signs[first_neg:]):
        ok = False
        print("initial segment fails at s =", s)
for s in range(0, SMAX - 2):
    if not (h(s) <= h(s + 1) <= h(s + 2) <= h(s) + 1):
        ok = False
        print("h chain fails at s =", s)
for s in range(0, 60):
    for l in range(0, s + 3):
        if D(s + 1, l) != D(s, l) + D(s, l - 1):
            ok = False
            print("Pascal fails", s, l)
    for l in range(1, s + 1):
        lhs = D(s + 2, l + 1)
        rho = Fraction(l, s - l + 1)
        rhs = 4 * D(s, l) + comb(s, l) * (Fraction(s - l, l + 1) - 3 + 2 * rho)
        if lhs != rhs:
            ok = False
            print("two-step identity fails", s, l)
    for l in range(-1, s + 3):
        if Fraction(S(s + 1, l), 2 ** (s + 1)) > Fraction(S(s, l), 2 ** s):
            ok = False
            print("2^-s S_s(l) increases", s, l)
print("Part A (h_s chain to s=%d, identities to s=60):" % SMAX, "ok" if ok else "FAIL")


# ---------------- Part B ----------------
def formula(m, r, k):
    best = None
    for p in range(0, m + 1):
        for s in range(0, m - p + 1):
            if 2 * p + s > k:
                continue
            val = max(2 ** (m - p - s + q) * S(s, r - q) for q in range(0, min(p, r) + 1))
            best = val if best is None else min(best, val)
    return best


def adaptive(m, r, k):
    """Abstract record model.  State: u untouched sites, s sites read once with a
    constant answer, q doubles still in disagreement (resolved doubles and sites
    whose single read already showed a switch carry no uncertainty).
    Observer: stop, or read an untouched site, or read the second member of a
    single.  Adversary: on a first read answer 'constant' or 'switched' (known);
    on a second read answer 'mismatch' (only if q < r) or 'resolved'.
    Leaf value: number of terminal index vectors = 2^(u+q) * S_s(r-q)."""

    @lru_cache(maxsize=None)
    def V(u, s, q, k):
        best = 2 ** (u + q) * S(s, r - q)
        if k == 0:
            return best
        if u > 0:
            worst = max(V(u - 1, s + 1, q, k - 1), V(u - 1, s, q, k - 1))
            best = min(best, worst)
        if s > 0:
            opts = [V(u, s - 1, q, k - 1)]
            if q < r:
                opts.append(V(u, s - 1, q + 1, k - 1))
            best = min(best, max(opts))
        return best

    return V(m, 0, 0, k)


count = 0
for m in range(1, 11):
    for r in range(0, m + 1):
        for k in range(0, 2 * m + 1):
            f = formula(m, r, k)
            a = adaptive(m, r, k)
            count += 1
            if f != a:
                ok = False
                print("MISMATCH m=%d r=%d k=%d formula=%d adaptive=%d" % (m, r, k, f, a))
        if formula(m, r, 2 * m) != 2 ** r:
            ok = False
            print("M_2m != 2^r at", m, r)
        # monotone in k
        vals = [formula(m, r, k) for k in range(0, 2 * m + 1)]
        if any(vals[i + 1] > vals[i] for i in range(len(vals) - 1)):
            ok = False
            print("M_k not monotone", m, r)
print("Part B: formula (2) = adaptive recursion on %d cases (m<=10)" % count, "ok" if ok else "FAIL")

# printed values of M_k
for (m, r) in [(4, 2), (6, 3), (8, 4)]:
    print("m=%d r=%d  M_k for k=0..2m:" % (m, r), [formula(m, r, k) for k in range(0, 2 * m + 1)])

print("RESULT: PASS" if ok else "RESULT: FAIL")
