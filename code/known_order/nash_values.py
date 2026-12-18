"""Theorems 6, 7 and 11 against an independent equilibrium solver (Sections 8, 9 and 13).

nash_solver.py enumerates status patterns and maximizes a concave objective on each
equilibrium polytope (floating point); agreement is required to relative tolerance 1e-6.
(The Nash part of Theorem 4 is checked with the same solver in early_nash_values.py.)
  B. Theorem 6: formula (1) against the solver on nine cells with project readings
     (including the K4 example at W = 7 and W = 9), and the positive-mass criterion;
  C. Theorem 7, the K4 example, exact (fractions): the crossings, alpha = 5/18 at W = 7 and
     11/32 at W = 9, t* = 3/8 with (15/128)^3, and t = 11/30 with
     (1919/16200)^2 (1859/16200) > (15/128)^3; the numerical optimum of (1) at W = 9 is at
     least the value at t = 11/30;
  D. Theorem 11: the seven-player network (pair weights 8, project weights 2, 1, 1,
     project threshold 5/2): the best Nash mass 1/32 from the solver; the block dynamics
     and their strict limits; the closed form (B/4) min{At, (1-A)(1-t)} is maximized at
     t = 1/2 with value 1/32 on a grid of step 1/400 (exact); p_b1 + p_b2 = 3/2 forces one
     fair and one pure site.
Needs numpy and scipy.

Run from the repository root:  python3 -I -B code/known_order/nash_values.py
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


# (B) Theorem 6, formula (1), against the solver on cells with project readings
print("(B) Theorem 6, formula (1)")
cases = [
    (3, [(1, 2), (1, 3), (2, 3)], 5, {}, {(1, 2): 0, (1, 3): 0, (2, 3): 0}, "triangle, all edges read 0"),
    (3, [(1, 2), (2, 3)], 5, {}, {(1, 2): 0}, "path, edge 12 read 0 (23 unresolved)"),
    (3, [(1, 2), (2, 3)], 5, {}, {(1, 2): 0, (2, 3): 0}, "path, both edges read 0"),
    (3, [(1, 2), (1, 3)], 5, {1: 1}, {}, "star, centre known 1"),
    (3, [(1, 2), (2, 3)], 5, {1: 0}, {(2, 3): 0}, "path, x1=0 known, 23 read 0"),
    (3, [(1, 2, 3)], 3, {3: 1}, {(1, 2, 3): 0}, "hyperedge 123, x3=1, read 0"),
    (4, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], 7, {4: 1}, {(1, 2): 0, (1, 3): 0, (2, 3): 0}, "K4 example W=7"),
    (4, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)], 9, {4: 1}, {(1, 2): 0, (1, 3): 0, (2, 3): 0}, "K4 example W=9"),
    (4, [(1, 2), (2, 3), (3, 4)], 5, {2: 1}, {(3, 4): 0}, "path 4, x2=1, 34 read 0"),
]
k4w9 = None
for (m, edges, W, known, readings, label) in cases:
    xs = cell_targets(m, edges, known, readings)
    sv = solver_value(m, edges, W, xs)
    fv = formula1(m, edges, W, xs)
    # positive-mass criterion of Theorem 6
    I = [i for i in range(1, m + 1) if len(set(x[i - 1] for x in xs)) > 1]
    fixed = {i: xs[0][i - 1] for i in range(1, m + 1) if i not in I}
    Fam = [tuple(i for i in e if i in I) for e, b in readings.items()
           if b == 0 and not any(fixed.get(j, 1) == 0 for j in e if j not in I)]
    crit = True
    for e in edges:
        if any(fixed.get(j, 1) == 0 for j in e if j not in I):
            continue
        pr = set(i for i in e if i in I)
        if len(pr) >= 2 and not any(set(f) <= pr for f in Fam):
            crit = False
    if crit:
        good = close(sv, fv)
    else:
        good = sv < 1e-12
    check(f"{label}: solver {sv:.8g}, formula (1) {fv:.8g}, criterion {crit}", good)
    if label == "K4 example W=9":
        k4w9 = (sv, fv)

# (C) Theorem 7: K4 example exact numbers
print("(C) Theorem 7, K4 example (exact)")
for W, alpha_claim in [(7, F(5, 18)), (9, F(11, 32))]:
    d, r = 3, 1
    # crossing: (1-A)(1-t) = A t  <=>  t = 1-A  (r=1),  A = 1/2 + (d/2 - t)/W
    t = (F(1, 2) - F(d, 2) / W) / (1 - F(1, W))  # from t = 1/2 - (d/2 - t)/W
    A = F(1, 2) + (F(d, 2) - r * t) / W
    assert (1 - A) * (1 - t) == A * t
    g0 = F(r, W) / (1 - A) - F(r) / (1 - t)
    g1 = F(r) / t - F(r) / (W * A)
    alpha = -g0 / (g1 - g0)
    check(f"W={W}: crossing t*={t}, alpha={alpha} (claimed {alpha_claim})", alpha == alpha_claim)
    check(f"W={W}: STAB(triangle) holds iff 3*alpha<=1: {3 * alpha <= 1}", (3 * alpha <= 1) == (W == 7))
t = F(3, 8); W = 9
A = F(1, 2) + (F(3, 2) - t) / W
L1 = A * t / 2; L0 = (1 - A) * (1 - t) / 2
check("W=9: t*=3/8 gives L0=L1=15/128", L0 == L1 == F(15, 128))
t = F(11, 30)
A = F(1, 2) + (F(3, 2) - t) / W
L1 = A * t / 2; L0 = (1 - A) * (1 - t) / 2
check("W=9, t=11/30: L0=1919/16200, L1=1859/16200", L0 == F(1919, 16200) and L1 == F(1859, 16200))
val = min(L0 ** 3, L0 ** 2 * L1)
check("min over independent sets of the triangle is L0^2 L1", val == L0 ** 2 * L1)
check("(1919/16200)^2 (1859/16200) > (15/128)^3", val > F(15, 128) ** 3)
print("   exact: (15/128)^3 =", float(F(15, 128) ** 3), "; t=11/30 value =", float(val))
check("W=9: numerical optimum of (1) at least the t=11/30 value", k4w9[1] >= float(val) * (1 - 1e-9) and k4w9[0] >= float(val) * (1 - 1e-6))

# (D) Theorem 11: the seven-player network
print("(D) Theorem 11")
players = ['a0', 'a1', 'a2', 'b0', 'b1', 'b2', 'f']
theta = {'a0': 4, 'a1': 4, 'a2': 4, 'b0': 5, 'b1': 4.5, 'b2': 4.5, 'f': 2.5}
w = {v: {} for v in players}
def link(u, v, x):
    w[u][v] = x; w[v][u] = x
for k in range(3):
    link(f'a{k}', f'b{k}', 8)
link('f', 'b0', 2); link('f', 'b1', 1); link('f', 'b2', 1)
tg = []
for x0 in [0, 1]:
    tg.append({'a0': x0, 'b0': x0, 'f': x0, 'a1': 1, 'b1': 1, 'a2': 1, 'b2': 1})
best, prof = max_min_mass(players, theta, w, tg)
check(f"seven-player example: best Nash mass {best:.10f} = 1/32", close(best, 1 / 32))
# dynamics: blocks of a, b, project
for x0 in [0, 1]:
    st = {'a0': 0, 'a1': 0, 'a2': 0, 'b0': x0, 'b1': 1, 'b2': 1, 'f': 0}
    for rnd in range(4):
        for block in [['a0', 'a1', 'a2'], ['b0', 'b1', 'b2'], ['f']]:
            new = {}
            for v in block:
                D = sum(wt * st[u] for u, wt in w[v].items()) - theta[v]
                new[v] = 1 if D > 0 else (0 if D < 0 else st[v])
            st.update(new)
    strict = all((sum(wt * st[u] for u, wt in w[v].items()) - theta[v]) * (1 if st[v] else -1) > 0 for v in players)
    check(f"seven-player dynamics x0={x0}: limit {st}, strict", st == tg[x0] and strict)
# exact closed form on the optimal branch
def mass(t):
    A = F(1, 2) + 2 * (F(1, 2) - t) / 8
    B = F(1, 2) + (F(1, 2) - t) / 8
    return B / 4 * min(A * t, (1 - A) * (1 - t))
grid = [F(k, 400) for k in range(1, 400)]
check("closed form B/4 min{At,(1-A)(1-t)} maximised at t=1/2 on a 1/400 grid with value 1/32",
      max(grid, key=mass) == F(1, 2) and mass(F(1, 2)) == F(1, 32))
# invariance: p_b1 + p_b2 = 3/2 with each in {0,1/2,1}
sols = [(u, v) for u in [F(0), F(1, 2), F(1)] for v in [F(0), F(1, 2), F(1)] if u + v == F(3, 2)]
check("p_b1+p_b2=3/2 only with one fair and one pure-one site", sorted(sols) == [(F(1, 2), F(1)), (F(1), F(1, 2))])
print("RESULT: " + ("PASS" if ok else "FAIL"))
