"""Theorem 4 (Section 6), Nash part, against an independent equilibrium solver.

nash_solver.py enumerates status patterns and maximizes a concave objective on each
equilibrium polytope (floating point); agreement is required to relative tolerance 1e-6.
On four networks (the path 1-2-3 with W = 5, the hyperedge 123 with W = 3, the path
1-2-3-4 with W = 5, the star with centre 1 and W = 5), for every hidden set I and every
branch of direct readings of the other sites, the best Nash mass guaranteed on the all-ones
branch and on the worst branch equals 2^-g_N(I) (zero when g_N(I) is infinite, that is
when a project contains two hidden sites).
Needs numpy and scipy.

Run from the repository root:  python3 -I -B code/known_order/early_nash_values.py
"""
import itertools
import math
import numpy as np
from fractions import Fraction as F
from scipy.optimize import minimize
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nash_solver import max_min_mass, pair_project_game, target

ok = True
REL = 1e-6


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


def close(a, b):
    return abs(a - b) <= REL * max(abs(a), abs(b), 1e-300)


def cell_targets(m, edges, known, readings):
    """known: dict site->bit; readings: dict edge->bit (project readings). All x consistent."""
    xs = []
    for x in itertools.product([0, 1], repeat=m):
        if any(x[i - 1] != b for i, b in known.items()):
            continue
        if any(int(all(x[i - 1] for i in e)) != b for e, b in readings.items()):
            continue
        xs.append(x)
    return xs


def formula1(m, edges, W, xs):
    """Value of formula (1) for the cell xs (list of feasible x)."""
    I = [i for i in range(1, m + 1) if len(set(x[i - 1] for x in xs)) > 1]
    fixed = {i: xs[0][i - 1] for i in range(1, m + 1) if i not in I}
    d = {i: sum(1 for e in edges if i in e) for i in range(1, m + 1)}
    # unblocked projections
    r = {i: 0 for i in I}
    for e in edges:
        if any(fixed.get(j, 1) == 0 for j in e if j not in I):
            continue
        proj = [i for i in e if i in I]
        if len(proj) == 1:
            r[proj[0]] += 1
    Js = sorted(set(tuple(x[i - 1] for i in I) for x in xs))

    def L(i, b, t):
        A = 0.5 + (d[i] / 2 - r[i] * t) / W
        return (1 - A) * (1 - t) ** r[i] / 2 if b == 0 else A * t ** r[i] / 2

    k = len(I)
    if k == 0:
        return 1.0

    def lg(tv, J):
        return sum(math.log(max(L(i, J[a], tv[a]), 1e-300)) for a, i in enumerate(I))
    best = -1e300
    for start in [0.5, 0.3, 0.4, 0.2]:
        x0 = np.array([start] * k + [min(lg([start] * k, J) for J in Js)])
        cons = [{'type': 'ineq', 'fun': (lambda x, J=J: lg(x[:k], J) - x[-1])} for J in Js]
        res = minimize(lambda x: -x[-1], x0, constraints=cons, method='SLSQP',
                       bounds=[(1e-9, 1 - 1e-9)] * k + [(None, None)], options={'maxiter': 500, 'ftol': 1e-15})
        tv = res.x[:k]
        best = max(best, min(lg(tv, J) for J in Js))
    return math.exp(best)


def solver_value(m, edges, W, xs, **kw):
    players, theta, w = pair_project_game(m, edges, W, **kw)
    tg = [target(m, edges, x) for x in xs]
    return max_min_mass(players, theta, w, tg)[0]


# (A) Theorem 4: early observations (singletons) on small graphs
print("(A) Theorem 4, Nash part")
for (m, edges, W, label) in [(3, [(1, 2), (2, 3)], 5, "path 1-2-3, W=5"),
                             (3, [(1, 2, 3)], 3, "hyperedge 123, W=3"),
                             (4, [(1, 2), (2, 3), (3, 4)], 5, "path 1-2-3-4, W=5"),
                             (3, [(1, 2), (1, 3)], 5, "star centre 1, W=5")]:
    d = {i: sum(1 for e in edges if i in e) for i in range(1, m + 1)}
    for r_ in range(0, m + 1):
        for Iset in itertools.combinations(range(1, m + 1), r_):
            Dset = [i for i in range(1, m + 1) if i not in Iset]
            indep = all(len([i for i in e if i in Iset]) <= 1 for e in edges)
            g = sum(2 + d[i] for i in Iset) if indep else None
            pred = 2.0 ** (-g) if indep else 0.0
            vals = []
            for bits in itertools.product([0, 1], repeat=len(Dset)):
                known = dict(zip(Dset, bits))
                xs = cell_targets(m, edges, known, {})
                vals.append((bits, solver_value(m, edges, W, xs)))
            allones = [v for b, v in vals if all(b)][0]
            worst = min(v for b, v in vals)
            good = close(allones, pred) if indep else allones < 1e-12
            good = good and (close(worst, pred) if indep else worst < 1e-12)
            check(f"{label}: hidden {Iset}: all-ones value {allones:.6g} = worst {worst:.6g} = 2^-g = {pred:.6g}", good)
print("RESULT: " + ("PASS" if ok else "FAIL"))
