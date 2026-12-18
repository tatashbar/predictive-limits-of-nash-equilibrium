"""Proposition 25 (time-dependent risk), Section 29.

Checks, in exact rational arithmetic except where stated:
  1. known fair races without projects: with l unresolved pairs the best Nash overlap is
     2^-ceil(l/2) (exhaustive over all Nash reports, l <= 7);
  2. one unresolved site with known probability p and a project to a settled site: the
     best Nash overlap is max(p, 1 - p) (pure reports and a grid of step 1/100 of the
     indifferent project probability);
  3. the bound |R_N(t) - sum_i s_i min(p_i, 1 - p_i)| <= 2 sum_{i<j} s_i s_j, with the
     exact values on records with at most one unresolved pair and the extreme losses 0
     and 1 on the others, on 2000 random cases (fixed seed);
  4. the unrestricted formula against a linear program (floating point, scipy) for m = 2.
Needs numpy and scipy (the linear program only).

Run from the repository root:  python3 -I -B code/revision_rates/time_dependent_risk.py
"""
import itertools
import random
from fractions import Fraction as Fr
from math import ceil

ok = True

# 1
for l in range(0, 8):
    best = Fr(0)
    for rep in itertools.product((0, 1, "M"), repeat=l):
        J = sum(1 for v in rep if v == "M")
        ov = Fr(0)
        for w in itertools.product((0, 1), repeat=l):
            if any(rep[i] != "M" and rep[i] != w[i] for i in range(l)):
                continue
            ov += min(Fr(1, 4 ** J), Fr(1, 2 ** l))
        best = max(best, ov)
    good = best == Fr(1, 2 ** ceil(l / 2))
    ok &= good
    print("fair races, l=%d unresolved: best Nash overlap %s, claimed 2^-ceil(l/2) = %s %s" % (
        l, best, Fr(1, 2 ** ceil(l / 2)), "ok" if good else "FAIL"))

# 2: site 0 unresolved with a project to a settled site 1 at bit 1 (the case where
# the project can mix); W = 3, d_0 = 1.
W = 3
for p in [Fr(1, 10), Fr(1, 3), Fr(1, 2), Fr(7, 10)]:
    best = max(p, 1 - p)  # pure reports y(1), y(0)
    # covering report: b_0 fair, project probability q in [0,1], a_0 from indifference
    for k in range(0, 101):
        q = Fr(k, 100)
        A = Fr(1, 2) + (Fr(1, 2) - q) / W
        ov = min(A / 2 * q, p) + min((1 - A) / 2 * (1 - q), 1 - p)
        if ov > best:
            best = ov
    good = best == max(p, 1 - p)
    ok &= good
    print("one unresolved site, p=%s: best overlap %s %s" % (p, best, "ok" if good else "FAIL"))

# 3
rng = random.Random(25)
for trial in range(2000):
    m = rng.randint(1, 5)
    s = [Fr(rng.randint(0, 20), 20) for _ in range(m)]
    p = [Fr(rng.randint(0, 20), 20) for _ in range(m)]
    lo = Fr(0)
    hi = Fr(0)
    for I in itertools.product((0, 1), repeat=m):
        PI = Fr(1)
        for i in range(m):
            PI *= s[i] if I[i] else 1 - s[i]
        l = sum(I)
        if l == 0:
            continue
        if l == 1:
            i = I.index(1)
            lo += PI * min(p[i], 1 - p[i])
            hi += PI * min(p[i], 1 - p[i])
        else:
            hi += PI
    target = sum(s[i] * min(p[i], 1 - p[i]) for i in range(m))
    bound = 2 * sum(s[i] * s[j] for i in range(m) for j in range(i + 1, m))
    if not (abs(lo - target) <= bound and abs(hi - target) <= bound):
        ok = False
        print("bound fails", s, p)
print("Nash time bound holds for the extreme admissible losses on 2000 random cases", "ok" if ok else "FAIL")

# 4
try:
    import numpy as np
    from scipy.optimize import linprog

    def tv(P, Q):
        return sum(abs(P[k] - Q[k]) for k in P) / 2

    for (e, s) in [([Fr(1, 8), Fr(3, 8)], [Fr(1, 2), Fr(1, 3)]), ([Fr(0), Fr(1, 4)], [Fr(2, 3), Fr(3, 4)])]:
        m = 2
        records = []
        for I in itertools.product((0, 1), repeat=m):
            Il = [i for i in range(m) if I[i]]
            Ol = [i for i in range(m) if not I[i]]
            for x in itertools.product((0, 1), repeat=len(Ol)):
                records.append((tuple(Il), tuple(Ol), x))
        corners = list(itertools.product(*[(ei, 1 - ei) for ei in e]))
        var = {}
        def v(key):
            if key not in var:
                var[key] = len(var)
            return var[key]
        v("z")
        for rec in records:
            for y in itertools.product((0, 1), repeat=len(rec[0])):
                v(("r", rec, y))
        rows, rhs, eqrows = [], [], []
        for ci, c in enumerate(corners):
            obj = {}
            for rec in records:
                Il, Ol, x = rec
                PI = Fr(1)
                for i in range(m):
                    PI *= s[i] if i in Il else 1 - s[i]
                Px = Fr(1)
                for k, i in enumerate(Ol):
                    Px *= c[i] if x[k] else 1 - c[i]
                wgt = PI * Px
                for y in itertools.product((0, 1), repeat=len(Il)):
                    q = Fr(1)
                    for k, i in enumerate(Il):
                        q *= c[i] if y[k] else 1 - c[i]
                    u = v(("u", ci, rec, y))
                    r = v(("r", rec, y))
                    rows.append(({r: 1, u: -1}, float(q)))
                    rows.append(({r: -1, u: -1}, -float(q)))
                    obj[u] = obj.get(u, 0) + float(wgt) / 2
            obj[v("z")] = -1
            rows.append((obj, 0.0))
        for rec in records:
            eqrows.append({v(("r", rec, y)): 1 for y in itertools.product((0, 1), repeat=len(rec[0]))})
        n = len(var)
        A = np.zeros((len(rows), n)); b = np.zeros(len(rows))
        for k, (row, r) in enumerate(rows):
            for j, val in row.items():
                A[k, j] = val
            b[k] = r
        Aeq = np.zeros((len(eqrows), n))
        for k, row in enumerate(eqrows):
            for j, val in row.items():
                Aeq[k, j] = val
        cvec = np.zeros(n); cvec[var["z"]] = 1
        res = linprog(cvec, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=np.ones(len(eqrows)), bounds=[(0, None)] * n, method="highs")
        formula = Fr(0)
        for I in itertools.product((0, 1), repeat=m):
            Il = [i for i in range(m) if I[i]]
            PI = Fr(1)
            for i in range(m):
                PI *= s[i] if I[i] else 1 - s[i]
            Q = {}
            for y in itertools.product((0, 1), repeat=len(Il)):
                q = Fr(1)
                for k, i in enumerate(Il):
                    q *= e[i] if y[k] else 1 - e[i]
                Q[y] = q
            Un = {y: Fr(1, 2 ** len(Il)) for y in Q}
            formula += PI * tv(Q, Un)
        good = abs(res.fun - float(formula)) < 1e-9
        ok &= good
        print("unrestricted expected loss e=%s s=%s: LP %.12f formula %s %s" % (
            [str(x) for x in e], [str(x) for x in s], res.fun, formula, "ok" if good else "FAIL"))
except ImportError:
    print("scipy missing; LP check skipped")

print("RESULT: PASS" if ok else "RESULT: FAIL")
