"""Budgets and designs: Theorem 4 (Section 6), Section 7, Proposition 5, Theorems 8 and 9.

Checks:
  1. Theorem 4 on the path example (sites 1 to 4, edges 12, 23, 34, lists 12, 34, 13),
     from the menu of Lemma 3, exact: the paragraph "Comparing signals" (target loss 3/4:
     costs 2 and 4 with belief categories, 1 and 2 with three-round histories, 1 and 3 with
     a public draw of bits 1 and 3; one hidden site costs at least 7/8 in Nash loss) and
     every row of the table of Section 7 (15/16, 7/8, 3/4, 63/64, 127/128, 0);
  2. Section 7 with unit-cost singletons on 200 random graphs (fixed seed), exact: R_N < 1
     iff the observed sites cover all edges, and the Nash exponent is the least weight
     (weights 2 + d_i) of an independent set of size m - b;
  3. Proposition 5: the threshold network of the proof, simulated for one sweep, on 60
     random formulas (fixed seed): feasible starts = distinct limits = 1 + #SAT (exact);
  4. Theorem 8 on all 14 graphs with 2 to 4 vertices and at least one edge, up to
     relabelling: the least adaptive budget for R_N < 1 (exact game-tree search over direct
     and edge probes; positive Nash coverage at each leaf decided by z3 in rational
     arithmetic) equals the vertex cover number; no fixed design with edge probes beats the
     best direct design (formula (1) evaluated in floating point by nash_solver.py,
     relative tolerance 1e-6);
  5. Theorem 9: the attainment inequality [2^-(t+2-l) (1 - l/W)]^v >= 2^-(t+2)u for all
     j <= r and l >= j (exact; t = 2 to 5, m < 40, two values of W), and the example with
     two hubs, nine peripheral sites and three queries (2^-32 fixed, 2^-28 adaptive; the
     best direct design has exponent 32).
Needs z3-solver, numpy and scipy.

Run from the repository root:  python3 -I -B code/known_order/budgets_and_designs.py
"""
import itertools
import math
import os
import random
import sys
from fractions import Fraction as F
import z3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nash_solver import formula1_value

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


# ---------------------------------------------------------------- Theorem 4 / Section 7 on the path example
m = 4
edges = [(1, 2), (2, 3), (3, 4)]
d = {i: sum(1 for e in edges if i in e) for i in range(1, m + 1)}
lists = [(1, 2), (3, 4), (1, 3)]


def menu(h, device=False):
    items = [((i,), 1) for i in range(1, m + 1)]  # singleton histories (b_i) or belief reports
    for S in lists:
        L = min(len(S), max(h - 1, 0))
        if L > 0:
            items.append((tuple(S[:L]), 1))
    if device:
        items.append(((1, 3), 1))
    return items


def gU(I):
    return len(I)


def gN(I):
    if any(len([i for i in e if i in I]) > 1 for e in edges):
        return math.inf
    return sum(2 + d[i] for i in I)


def best(h, budget, g, device=False):
    its = menu(h, device)
    bestg = math.inf
    bestJ = None
    for r in range(len(its) + 1):
        for J in itertools.combinations(range(len(its)), r):
            if sum(its[j][1] for j in J) > budget:
                continue
            cov = set()
            for j in J:
                cov |= set(its[j][0])
            I = [i for i in range(1, m + 1) if i not in cov]
            if g(I) < bestg:
                bestg, bestJ = g(I), [its[j][0] for j in J]
    return bestg, bestJ


def risk(g):
    return F(1) if g == math.inf else 1 - F(1, 2 ** g)


def least_cost(h, eta, g, device=False):
    for b in range(0, 10):
        gg, _ = best(h, b, g, device)
        if risk(gg) <= eta:
            return b
    return None


eta = F(3, 4)
check("belief categories only (h=0): costs 2 (U) and 4 (N) for loss 3/4",
      least_cost(0, eta, gU) == 2 and least_cost(0, eta, gN) == 4)
check("three-round histories (h=3): costs 1 (U) and 2 (N)", least_cost(3, eta, gU) == 1 and least_cost(3, eta, gN) == 2)


def least_cost_device(eta, g):
    # public draw revealing bits 1,3 for one unit, plus singleton reports only
    its = [((i,), 1) for i in range(1, m + 1)] + [((1, 3), 1)]
    for b in range(0, 10):
        for r in range(len(its) + 1):
            for J in itertools.combinations(range(len(its)), r):
                if sum(its[j][1] for j in J) > b:
                    continue
                cov = set().union(*[set(its[j][0]) for j in J]) if J else set()
                I = [i for i in range(1, m + 1) if i not in cov]
                if risk(g(I)) <= eta:
                    return b
    return None


check("public draw {1,3} plus singletons: costs 1 (U) and 3 (N)",
      least_cost_device(eta, gU) == 1 and least_cost_device(eta, gN) == 3)
check("one hidden site costs at least 7/8 in Nash loss", min(risk(gN([i])) for i in range(1, m + 1)) == F(7, 8))
rows = [((0, 3), 0, F(15, 16), F(1)), ((0, 2), 1, F(7, 8), F(1)), ((0, 2), 2, F(3, 4), F(63, 64)),
        ((3, 3), 1, F(3, 4), F(127, 128)), ((3, 3), 2, F(0), F(0))]
for (hs, b, ru, rn) in rows:
    good = True
    for h in range(hs[0], hs[1] + 1):
        if h == 0 and hs != (0, 3) and hs != (0, 2):
            continue
        good = good and risk(best(h, b, gU)[0]) == ru and risk(best(h, b, gN)[0]) == rn
    check(f"table row rounds {hs}, budget {b}: R_U={ru}, R_N={rn}", good)
# the listed purchases
check("b2,b3 at h<=2 gives R_U=3/4 and R_N=63/64", risk(gU([1, 4])) == F(3, 4) and risk(gN([1, 4])) == F(63, 64))
check("output 13 at h=3 gives R_U=3/4 and R_N=127/128", risk(gU([2, 4])) == F(3, 4) and risk(gN([2, 4])) == F(127, 128))
check("hiding 2,4 costs 7 in the Nash exponent", gN([2, 4]) == 7)

# Section 7: singleton probes on random graphs: formula and vertex-cover test
random.seed(5)
good = True
for trial in range(200):
    n = random.randint(2, 6)
    E = [e for e in itertools.combinations(range(1, n + 1), 2) if random.random() < 0.4]
    dd = {i: sum(1 for e in E if i in e) for i in range(1, n + 1)}
    for b in range(0, n + 1):
        gmin = math.inf
        for D in itertools.combinations(range(1, n + 1), b):
            I = [i for i in range(1, n + 1) if i not in D]
            if any(e[0] in I and e[1] in I for e in E):
                continue
            gmin = min(gmin, sum(2 + dd[i] for i in I))
        cover = any(all(e[0] in D or e[1] in D for e in E) for D in itertools.combinations(range(1, n + 1), b))
        if (gmin < math.inf) != cover:
            good = False
        # minimum weight independent set of size n-b
        mw = min([sum(2 + dd[i] for i in S) for S in itertools.combinations(range(1, n + 1), n - b)
                  if not any(e[0] in S and e[1] in S for e in E)], default=math.inf)
        if mw != gmin:
            good = False
check("Section 7: R_N<1 with b singletons iff a vertex cover of size b; exponent = min-weight independent set of size m-b", good)

# ---------------------------------------------------------------- Proposition 5 reduction
def prop5(nvars, clauses):
    lits = [('p', v) for v in range(nvars)] + [('n', v) for v in range(nvars)]
    bits = lits + ['s', 't']
    obs = []  # (kind, inputs, required)
    for v in range(nvars):
        obs.append(('OR', [('p', v), ('n', v)], 1))
        obs.append(('AND', [('p', v), ('n', v)], 0))
    obs.append(('OR', ['s', 't'], 1))
    obs.append(('AND', ['s', 't'], 0))
    for v in range(nvars):
        obs.append(('AND', ['s', ('p', v)], 0))
    for cl in clauses:
        ins = sorted(set(('p', abs(l) - 1) if l > 0 else ('n', abs(l) - 1) for l in cl), key=str) + ['s']
        obs.append(('OR', ins, 1))
    # threshold network: pairs (weight W), observers with unit links
    deg = {b: sum(1 for o in obs if b in o[1]) for b in bits}
    W = 2 * max(deg.values()) + 1
    count = 0
    limits = set()
    for x in itertools.product([0, 1], repeat=len(bits)):
        st = {('a', b): 0 for b in bits}
        st.update({('b', b): xv for b, xv in zip(bits, x)})
        st.update({('o', k): 0 for k in range(len(obs))})
        # one sweep: pairs then observers (best responses with the stated thresholds)
        for b in bits:
            Da = W * st[('b', b)] - F(W, 2)
            st[('a', b)] = 1 if Da > 0 else 0
        for b in bits:
            Db = W * st[('a', b)] + sum(st[('o', k)] for k, o in enumerate(obs) if b in o[1]) - F(W + deg[b], 2)
            st[('b', b)] = 1 if Db > 0 else 0
        rec = []
        for k, o in enumerate(obs):
            tot = sum(st[('b', b)] for b in o[1])
            thr = F(1, 2) if o[0] == 'OR' else len(o[1]) - F(1, 2)
            st[('o', k)] = 1 if tot - thr > 0 else 0
            rec.append(st[('o', k)] == o[2])
        if all(rec):
            count += 1
            limits.add(tuple(st[('b', b)] for b in bits))
    nsat = 0
    for a in itertools.product([0, 1], repeat=nvars):
        if all(any((a[abs(l) - 1] == 1) if l > 0 else (a[abs(l) - 1] == 0) for l in cl) for cl in clauses):
            nsat += 1
    return count, len(limits), nsat


random.seed(11)
good = True
for trial in range(60):
    nv = random.randint(1, 3)
    cls = []
    for k in range(random.randint(0, 5)):
        cls.append([random.choice([1, -1]) * random.randint(1, nv) for _ in range(random.randint(1, 3))])
    cnt, nl, ns = prop5(nv, cls)
    if not (cnt == 1 + ns and nl == cnt):
        good = False
        print("   prop5 mismatch", nv, cls, cnt, nl, ns)
check("Proposition 5: feasible starts = distinct limits = 1 + #SAT on 60 random formulas (simulated network)", good)

# ---------------------------------------------------------------- Theorem 8
_last = {}


def coverable_exact(mm, E, xs):
    """exact Nash (kappa=0) positive coverage of the cell xs, pairs + edge projects, W = 2 dmax + 1;
    the equilibrium constraints of one game are built once, the coverage constraints of each cell
    are added in a push/pop scope"""
    key = (mm, tuple(E))
    if _last.get("key") != key:
        dd = {i: sum(1 for e in E if i in e) for i in range(1, mm + 1)}
        W = 2 * max(list(dd.values()) + [0]) + 1
        s = z3.Solver()
        p = {}
        th, w = {}, {}
        for i in range(1, mm + 1):
            th[('a', i)] = F(W, 2); th[('b', i)] = F(W + dd[i], 2)
            w.setdefault(('a', i), {})[('b', i)] = W; w.setdefault(('b', i), {})[('a', i)] = W
        for e in E:
            th[('f', e)] = F(3, 2); w.setdefault(('f', e), {})
            for i in e:
                w[('f', e)][('b', i)] = 1; w[('b', i)][('f', e)] = 1
        for v in th:
            p[v] = z3.Real(str(v))
        for v in th:
            D = z3.Sum([z3.RealVal(str(wt)) * p[u] for u, wt in w[v].items()]) - z3.RealVal(f"{th[v].numerator}/{th[v].denominator}")
            s.add(p[v] >= 0, p[v] <= 1, z3.Implies(p[v] > 0, D >= 0), z3.Implies(p[v] < 1, D <= 0))
        _last.clear()
        _last.update(key=key, s=s, p=p, th=th)
    s, p, th = _last["s"], _last["p"], _last["th"]
    s.push()
    for v in th:
        vals = set()
        for x in xs:
            if v[0] in 'ab':
                vals.add(x[v[1] - 1])
            else:
                vals.add(x[v[1][0] - 1] * x[v[1][1] - 1])
        if 1 in vals:
            s.add(p[v] > 0)
        if 0 in vals:
            s.add(p[v] < 1)
    res = s.check() == z3.sat
    s.pop()
    return res


def adaptive_min_budget(mm, E):
    probes = [('v', i) for i in range(1, mm + 1)] + [('e', e) for e in E]
    allx = list(itertools.product([0, 1], repeat=mm))
    memo = {}

    def ans(pr, x):
        return x[pr[1] - 1] if pr[0] == 'v' else x[pr[1][0] - 1] * x[pr[1][1] - 1]

    def win(cell, k):
        key = (cell, k)
        if key in memo:
            return memo[key]
        res = coverable_exact(mm, E, list(cell))
        if not res and k > 0:
            for pr in probes:
                parts = {}
                for x in cell:
                    parts.setdefault(ans(pr, x), []).append(x)
                if len(parts) == 1:
                    continue
                if all(win(tuple(c), k - 1) for c in parts.values()):
                    res = True
                    break
        memo[key] = res
        return res
    for k in range(0, mm + 1):
        if win(tuple(allx), k):
            return k
    return None


def tau(mm, E):
    for k in range(mm + 1):
        if any(all(e[0] in D or e[1] in D for e in E) for D in itertools.combinations(range(1, mm + 1), k)):
            return k


graphs = []
for mm in [2, 3, 4]:
    allE = list(itertools.combinations(range(1, mm + 1), 2))
    seen = set()
    for r in range(1, len(allE) + 1):
        for E in itertools.combinations(allE, r):
            # canonical form up to relabelling
            canon = min(tuple(sorted(tuple(sorted((perm[a - 1], perm[b - 1]))) for a, b in E))
                        for perm in itertools.permutations(range(1, mm + 1)))
            if canon not in seen:
                seen.add(canon)
                graphs.append((mm, list(canon)))
good = True
for (mm, E) in graphs:
    a = adaptive_min_budget(mm, E)
    if a != tau(mm, E):
        good = False
        print("   adaptive budget mismatch", mm, E, a, tau(mm, E))
check(f"Theorem 8: adaptive least budget for R_N<1 = vertex cover number on all {len(graphs)} graphs with 2-4 vertices (exact)", good)

good = True
for (mm, E) in graphs:
    dd = {i: sum(1 for e in E if i in e) for i in range(1, mm + 1)}
    W = 2 * max(dd.values()) + 1
    probes = [('v', i) for i in range(1, mm + 1)] + [('e', e) for e in E]
    for k in range(1, mm):
        direct = max([2.0 ** (-sum(2 + dd[i] for i in S)) for S in itertools.combinations(range(1, mm + 1), mm - k)
                      if not any(e[0] in S and e[1] in S for e in E)], default=0.0)
        bestmixed = 0.0
        for design in itertools.combinations(probes, k):
            cells = {}
            for x in itertools.product([0, 1], repeat=mm):
                key = tuple(x[pr[1] - 1] if pr[0] == 'v' else x[pr[1][0] - 1] * x[pr[1][1] - 1] for pr in design)
                cells.setdefault(key, []).append(x)
            worst = min(formula1_value(mm, E, W, xs) for xs in cells.values())
            bestmixed = max(bestmixed, worst)
        if bestmixed > direct * (1 + 1e-6) + 1e-15:
            good = False
            print("   fixed design beats direct", mm, E, k, bestmixed, direct)
check("Theorem 8: no fixed design with edge probes beats the best direct design (graphs with 2-4 vertices, k<m)", good)

# ---------------------------------------------------------------- Theorem 9
good = True
cases = 0
for t in range(2, 6):
    r, c = t // 2, (t + 1) // 2
    for mm in range(2, 40):
        Wmin = 2 * (mm + t - 1) + 1
        for k in range(c + 2 * r, mm):
            u = mm - k + c
            if u < 2 * t + 3:
                continue
            cases += 1
            for W in [Wmin, Wmin + 7]:
                target_mass = F(1, 2 ** ((t + 2) * u))
                for j in range(0, r + 1):
                    v = u + 2 * j
                    if v > mm:
                        good = False
                    for l in range(j, t + 1):
                        if l == 0 and j > 0:
                            continue
                        massv = (F(2 ** l, 2 ** (t + 2)) * (1 - F(l, W))) ** v
                        if massv < target_mass:
                            good = False
check(f"Theorem 9: attainment bound [2^-(t+2-l)(1-l/W)]^v >= 2^-(t+2)u for all j<=r, l>=j ({cases} parameter sets, exact)", good)
t, mm, k = 2, 9, 3
r, c = 1, 1
u = mm - k + c
check("box: t=2, m=9, k=3 satisfies k>=c+2r and u>=2t+3", k >= c + 2 * r and u >= 2 * t + 3)
check("box: adaptive 2^-28, fixed 2^-32", (t + 2) * u == 28 and (t + 2) * (u + r) == 32)
# fixed value via Theorems 4 and 8: best direct design on hubs clique + periphery
n = t + mm
E = [(a, b) for a in range(1, t + 1) for b in range(a + 1, t + 1)] + [(h, p) for h in range(1, t + 1) for p in range(t + 1, n + 1)]
dd = {i: sum(1 for e in E if i in e) for i in range(1, n + 1)}
gbest = min(sum(2 + dd[i] for i in S) for S in itertools.combinations(range(1, n + 1), n - k)
            if not any(e[0] in S and e[1] in S for e in E))
check("box: best direct design exponent = 32", gbest == 32)
print("RESULT: " + ("PASS" if ok else "FAIL"))
