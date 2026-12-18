"""Theorem 23 (optimal Nash reports for independent races), Section 27, and the two checks of Section 31.

m disjoint coordination pairs; terminal bits independent with P(bit i = 1) = p_i in
[e_i, 1 - e_i]. Nash reports: each pair either a pure match (0 or 1) or both members
mixing fairly (the only equilibria of an isolated pair). Overlap = sum over atoms of
min(report, target) = 1 - TV.
Checks, in exact rational arithmetic (fractions):
  1. on all 780 rectangles with m <= 4 and endpoints in {0, 1/8, 1/4, 3/8, 1/2}, in every
     order of the pairs, and on 205 random rectangles with m <= 4 and endpoints from a finer
     grid (fixed seed): brute force over all Nash reports and all corners of the rectangle
     equals max_j H_j (H_j computed on the sorted endpoints); some optimal report mixes at
     least ceil(m/3) pairs; the uniform report attains TV(Q_e, Unif) at every corner;
  2. the unrestricted value against a linear program (floating point, scipy) on three
     rectangles;
  3. sharpness: ceil(m/3) endpoints 0 and the rest 1/2 (m <= 8): H_j = 0 below ceil(m/3),
     4^-ceil(m/3) there, halving afterwards;
  4. Section 31: e = (1/8, 3/8) gives the overlaps 3/64, 19/64, 15/64, unrestricted risk
     3/8 and Nash risk 45/64; five endpoints a = 1/4096 and two 1/2 give
     H_5 = 2^-10 + rho/4, H_6 = 2^-11 + rho/2, H_7 = 2^-12 + rho with 4a < rho < 8a and
     H_6 < H_5 < H_7.
Needs numpy and scipy (the linear program only).

Run from the repository root:  python3 -I -B code/revision_rates/races.py
"""
import itertools
import random
from fractions import Fraction as Fr
from math import ceil

ok = True


def H(e, j):
    """H_j of Theorem 23 for e sorted increasingly."""
    m = len(e)
    tail = Fr(1)
    for i in range(j, m):
        tail *= e[i]
    tot = Fr(0)
    for y in itertools.product((0, 1), repeat=j):
        mass = tail
        for i in range(j):
            mass *= e[i] if y[i] == 1 else 1 - e[i]
        tot += min(Fr(1, 4 ** j), mass)
    return tot


def overlap(report, p):
    """report: tuple of 0, 1 or 'M' per pair; p: probabilities of bit 1."""
    m = len(p)
    J = [i for i in range(m) if report[i] == "M"]
    tot = Fr(0)
    for w in itertools.product((0, 1), repeat=m):
        if any(report[i] != "M" and report[i] != w[i] for i in range(m)):
            continue
        rmass = Fr(1, 4 ** len(J))
        tmass = Fr(1)
        for i in range(m):
            tmass *= p[i] if w[i] == 1 else 1 - p[i]
        tot += min(rmass, tmass)
    return tot


def overlap_from_law(report, q):
    """The same overlap as overlap(report, p), with the target law q = law(p) given as a dict."""
    m = len(report)
    rmass = Fr(1, 4 ** sum(1 for v in report if v == "M"))
    tot = Fr(0)
    for w, tmass in q.items():
        if any(report[i] != "M" and report[i] != w[i] for i in range(m)):
            continue
        tot += min(rmass, tmass)
    return tot


def best_nash_bruteforce(e):
    m = len(e)
    best = None
    best_reports = []
    laws = [law(c) for c in itertools.product(*[(ei, 1 - ei) for ei in e])]  # target laws at the corners
    for rep in itertools.product((0, 1, "M"), repeat=m):
        worst = min(overlap_from_law(rep, q) for q in laws)
        if best is None or worst > best:
            best, best_reports = worst, [rep]
        elif worst == best:
            best_reports.append(rep)
    return best, best_reports


def tv(P, Q):
    keys = set(P) | set(Q)
    return sum(abs(P.get(k, 0) - Q.get(k, 0)) for k in keys) / 2


def law(p):
    out = {}
    for w in itertools.product((0, 1), repeat=len(p)):
        v = Fr(1)
        for i, b in enumerate(w):
            v *= p[i] if b else 1 - p[i]
        out[w] = v
    return out


def check_rectangle(e_ordered):
    """Brute force on the rectangle as given (pairs in any order); H_j on the sorted endpoints."""
    m = len(e_ordered)
    e = sorted(e_ordered)
    bf, reps = best_nash_bruteforce(list(e_ordered))
    Hs = [H(e, j) for j in range(m + 1)]
    good = (bf == max(Hs))
    # some optimal brute-force report mixes at least ceil(m/3) pairs
    good &= any(sum(1 for v in r if v == "M") >= ceil(m / 3) for r in reps)
    # unrestricted: uniform report attains TV(Q_e, Unif) at every corner
    unif = {w: Fr(1, 2 ** m) for w in itertools.product((0, 1), repeat=m)}
    val = max(tv(unif, law(c)) for c in itertools.product(*[(ei, 1 - ei) for ei in e_ordered]))
    good &= (val == tv(law(e), unif))
    if not good:
        print("FAIL e=%s brute=%s H=%s" % (list(e_ordered), bf, Hs))
    return good


# (1a) every rectangle with endpoints in {0, 1/8, 1/4, 3/8, 1/2}, m = 1, ..., 4, in every order
grid5 = [Fr(k, 8) for k in range(5)]
nrect = 0
good_all = True
for m in range(1, 5):
    for e_ord in itertools.product(grid5, repeat=m):
        good_all &= check_rectangle(e_ord)
        nrect += 1
ok &= good_all
print("Theorem 23: brute force over all Nash reports and corners = max_j H_j on all %d rectangles with endpoints"
      " in {0, 1/8, 1/4, 3/8, 1/2} and m <= 4" % nrect, "ok" if good_all else "FAIL")

# (1b) random rectangles with endpoints from a finer grid (fixed seed)
rng = random.Random(23)
grid = [Fr(0), Fr(1, 16), Fr(1, 8), Fr(1, 5), Fr(1, 4), Fr(1, 3), Fr(3, 8), Fr(2, 5), Fr(1, 2)]
ncases = 0
good_all = True
for m in range(1, 5):
    for trial in range(60 if m < 4 else 25):
        e = sorted(rng.choice(grid) for _ in range(m))
        good_all &= check_rectangle(tuple(e))
        ncases += 1
ok &= good_all
print("Theorem 23: the same on %d random rectangles with endpoints in {0, 1/16, 1/8, 1/5, 1/4, 1/3, 3/8, 2/5, 1/2}" % ncases,
      "ok" if good_all else "FAIL")

# Unrestricted lower bound: linear program (floating) for a few cases
try:
    import numpy as np
    from scipy.optimize import linprog
    for e in [[Fr(1, 8), Fr(3, 8)], [Fr(0), Fr(1, 4), Fr(1, 2)], [Fr(1, 5), Fr(1, 5), Fr(1, 3)]]:
        m = len(e)
        atoms = list(itertools.product((0, 1), repeat=m))
        corners = list(itertools.product(*[(ei, 1 - ei) for ei in e]))
        n = len(atoms)
        # variables: p (n), z, u[c][a] (len(corners)*n): u >= |p - q|
        nv = n + 1 + len(corners) * n
        c_obj = np.zeros(nv)
        c_obj[n] = 1
        A, b = [], []
        for ci, c in enumerate(corners):
            q = law(c)
            row = np.zeros(nv)
            for ai, a in enumerate(atoms):
                k = n + 1 + ci * n + ai
                r1 = np.zeros(nv); r1[ai] = 1; r1[k] = -1; A.append(r1); b.append(float(q[a]))
                r2 = np.zeros(nv); r2[ai] = -1; r2[k] = -1; A.append(r2); b.append(-float(q[a]))
                row[k] = 0.5
            row[n] = -1
            A.append(row); b.append(0)
        Aeq = np.zeros((1, nv)); Aeq[0, :n] = 1
        res = linprog(c_obj, A_ub=np.array(A), b_ub=np.array(b), A_eq=Aeq, b_eq=[1], bounds=[(0, None)] * nv, method="highs")
        exact = tv(law(e), {w: Fr(1, 2 ** m) for w in atoms})
        good = abs(res.fun - float(exact)) < 1e-9
        ok &= good
        print("LP unrestricted e=%s: LP %.12f exact TV(Q_e,Unif) %s %s" % ([str(x) for x in e], res.fun, exact, "ok" if good else "FAIL"))
except ImportError:
    print("scipy not available; LP cross check skipped")

# Sharpness example: ceil(m/3) endpoints 0, the rest 1/2: the unique optimum mixes exactly ceil(m/3)
for m in range(1, 9):
    j0 = ceil(m / 3)
    e = [Fr(0)] * j0 + [Fr(1, 2)] * (m - j0)
    Hs = [H(e, j) for j in range(m + 1)]
    best = max(Hs)
    good = Hs[j0] == best == Fr(1, 4 ** j0) and all(Hs[j] < best for j in range(m + 1) if j != j0)
    good &= all(Hs[j] == 0 for j in range(j0))
    good &= all(Hs[j + 1] * 2 == Hs[j] for j in range(j0, m))
    ok &= good
    print("sharpness m=%d: H = %s %s" % (m, [str(h) for h in Hs], "ok" if good else "FAIL"))

# ---- Section 31, first check ----
e = [Fr(1, 8), Fr(3, 8)]
Hs = [H(e, j) for j in range(3)]
unr = tv(law(e), {w: Fr(1, 4) for w in itertools.product((0, 1), repeat=2)})
good = Hs == [Fr(3, 64), Fr(19, 64), Fr(15, 64)] and unr == Fr(3, 8) and 1 - max(Hs) == Fr(45, 64)
good &= best_nash_bruteforce(e)[0] == Fr(19, 64)
ok &= good
print("Section 31 check 1: H =", [str(h) for h in Hs], "unrestricted", unr, "Nash risk", 1 - max(Hs), "ok" if good else "FAIL")

# ---- Section 31, second check ----
a = Fr(1, 4096)
e = [a] * 5 + [Fr(1, 2)] * 2
rho = 1 - (1 - a) ** 5
Hs = [H(e, j) for j in range(8)]
good = Hs[5] == Fr(1, 2 ** 10) + rho / 4 and Hs[6] == Fr(1, 2 ** 11) + rho / 2 and Hs[7] == Fr(1, 2 ** 12) + rho
good &= 4 * a < rho < 8 * a and Hs[6] < Hs[5] < Hs[7]
good &= all(Hs[j] < Hs[j + 1] for j in range(5))  # increasing up to j = 5, first decline at 6
good &= max(Hs) == Hs[7]
ok &= good
print("Section 31 check 2: H_0..H_7 (floats):", ["%.6g" % float(h) for h in Hs], "ok" if good else "FAIL")
print("  first decline after j = 5, global optimum j = 7; rho/a = %.6f" % float(rho / a))
print("rate rectangles in this program: %d (grid) + %d (random) + 3 (linear program) + 1 (e = (1/8, 3/8)) + 1 (seven pairs)"
      % (nrect, ncases))

print("RESULT: PASS" if ok else "RESULT: FAIL")
