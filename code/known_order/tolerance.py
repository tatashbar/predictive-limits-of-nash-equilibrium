"""Theorem 10 (tolerance thresholds), Section 12.

Pairs a_i, b_i (weight W, thresholds W/2 and (W + d_i)/2) and edge projects with threshold
3/2 + delta. A kappa-well-supported report: action 1 used implies D >= -kappa, action 0
used implies D <= kappa (D in units of 1/L).
  1. Exact decision (z3, rational arithmetic) of positive coverage on cells: the least
     number of direct probes on the all-ones branch (a lower bound for every adaptive
     policy) and the least size of a fixed design that covers every branch (an upper bound)
     both equal the three-range formula of Theorem 10; 11 graphs with 2 to 4 sites,
     W = 2 d_max + 1 and 2 d_max + 4, delta in {-1/7, -1/10, 0, 1/10, 1/7}, kappa at and
     around B, U_0 and C;
  2. the reports of the proof (exact, fractions): kappa-well-supported and covering every
     completion; for kappa >= C without probes the guaranteed mass is 2^-g;
  3. kappa >= C: at every budget k the design that maximizes the number of induced edges
     guarantees exactly 2^-g with g = 2(m - k) + |E| - max |E(H[D])|.
Needs z3-solver.

Run from the repository root:  python3 -I -B code/known_order/tolerance.py
"""
import itertools
from fractions import Fraction as F
import z3

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


def rv(q):
    return z3.RealVal(f"{q.numerator}/{q.denominator}")


def game(m, edges, W, delta):
    d = {i: sum(1 for e in edges if i in e) for i in range(1, m + 1)}
    th, w = {}, {}
    def add(v, t):
        th[v] = F(t); w.setdefault(v, {})
    def link(u, v, x):
        w[u][v] = F(x); w[v][u] = F(x)
    for i in range(1, m + 1):
        add(('a', i), F(W, 2)); add(('b', i), F(W + d[i], 2)); link(('a', i), ('b', i), W)
    for e in edges:
        add(('f', e), F(3, 2) + delta)
        for i in e:
            link(('f', e), ('b', i), 1)
    return th, w, d


def targets(m, edges, known):
    out = []
    for x in itertools.product([0, 1], repeat=m):
        if all(x[i - 1] == b for i, b in known.items()):
            t = {}
            for i in range(1, m + 1):
                t[('a', i)] = t[('b', i)] = x[i - 1]
            for e in edges:
                t[('f', e)] = int(x[e[0] - 1] and x[e[1] - 1])
            out.append(t)
    return out


_last = {}


def coverable(th, w, tg, kappa):
    """Exact decision (z3): is there a kappa-well-supported product report that gives positive
    probability to every target profile in tg? The equilibrium constraints of one game and one
    kappa are built once and kept; the coverage constraints of each cell are added in a
    push/pop scope."""
    key = (tuple((str(v), th[v], tuple(sorted((str(u), x) for u, x in w[v].items()))) for v in th), kappa)
    if _last.get("key") != key:
        s = z3.Solver()
        p = {v: z3.Real(str(v)) for v in th}
        for v in th:
            D = z3.Sum([rv(wt) * p[u] for u, wt in w[v].items()]) - rv(th[v])
            s.add(p[v] >= 0, p[v] <= 1)
            s.add(z3.Implies(p[v] > 0, D >= -rv(kappa)))
            s.add(z3.Implies(p[v] < 1, D <= rv(kappa)))
        _last.clear()
        _last.update(key=key, s=s, p=p)
    s, p = _last["s"], _last["p"]
    s.push()
    for v in th:
        vals = set(t[v] for t in tg)
        if 1 in vals:
            s.add(p[v] > 0)
        if 0 in vals:
            s.add(p[v] < 1)
    res = s.check() == z3.sat
    s.pop()
    return res


def predicted(m, edges, W, delta, kappa):
    C = F(1, 2) + delta
    B = abs(delta) * W / (W + 1)
    U0 = C * W / (W + 2)
    iso = sum(1 for i in range(1, m + 1) if not any(i in e for e in edges))
    alpha = max(len(S) for r in range(m + 1) for S in itertools.combinations(range(1, m + 1), r)
                if not any(e[0] in S and e[1] in S for e in edges))
    if kappa < B:
        return m - iso
    if kappa < U0:
        return m - alpha
    return 0


graphs = [
    (2, [(1, 2)]), (3, [(1, 2)]), (3, [(1, 2), (2, 3)]), (3, [(1, 2), (1, 3), (2, 3)]),
    (4, [(1, 2), (3, 4)]), (4, [(1, 2), (2, 3), (3, 4)]), (4, [(1, 2), (1, 3), (1, 4)]),
    (4, [(1, 2), (2, 3), (3, 4), (1, 4)]), (4, [(1, 2), (1, 3), (2, 3), (3, 4)]),
    (4, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]), (4, [(1, 2), (2, 3)]),
]
print("(1) least number of probes for risk below one")
for (m, edges) in graphs:
    dmax = max(sum(1 for e in edges if i in e) for i in range(1, m + 1))
    for W in [2 * dmax + 1, 2 * dmax + 4]:
        for delta in [F(-1, 7), F(-1, 10), F(0), F(1, 10), F(1, 7)]:
            C = F(1, 2) + delta
            B = abs(delta) * W / (W + 1)
            U0 = C * W / (W + 2)
            eps = F(1, 1000)
            kappas = sorted(set(k for k in [F(0), B / 2, B - eps, B, (B + U0) / 2, U0 - eps, U0, C, C + F(1, 10)] if k >= 0))
            th, w, d = game(m, edges, W, delta)
            for kappa in kappas:
                pred = predicted(m, edges, W, delta, kappa)
                lower = None
                for size in range(0, m + 1):
                    for D in itertools.combinations(range(1, m + 1), size):
                        if coverable(th, w, targets(m, edges, {i: 1 for i in D}), kappa):
                            lower = size
                            break
                    if lower is not None:
                        break
                upper = None
                for size in range(lower, m + 1):
                    for D in itertools.combinations(range(1, m + 1), size):
                        if all(coverable(th, w, targets(m, edges, dict(zip(D, bits))), kappa)
                               for bits in itertools.product([0, 1], repeat=size)):
                            upper = size
                            break
                    if upper is not None:
                        break
                if not (lower == upper == pred):
                    print(f"   m={m} E={edges} W={W} delta={delta} kappa={kappa}: lower={lower} upper={upper} predicted={pred}")
                    ok = False
    print(f"   graph m={m} E={edges}: done")
check("Theorem 10 thresholds: all-ones lower bound = fixed-design upper bound = formula on all cases", ok)

print("(2) explicit reports of the proof, exact")
ok2 = True
for (m, edges) in graphs:
    dmax = max(sum(1 for e in edges if i in e) for i in range(1, m + 1))
    for W in [2 * dmax + 1, 2 * dmax + 4]:
        for delta in [F(-1, 7), F(-1, 10), F(0), F(1, 10), F(1, 7)]:
            C = F(1, 2) + delta
            B = abs(delta) * W / (W + 1)
            U0 = C * W / (W + 2)
            th, w, d = game(m, edges, W, delta)
            kappas = sorted(set(k for k in [F(0), B, (B + U0) / 2, U0, (U0 + C) / 2, C, C + F(1, 10)] if k >= 0))
            for kappa in kappas:
                # the hidden set used by the proof
                if kappa < B:
                    hidden = [i for i in range(1, m + 1) if not any(i in e for e in edges)]
                elif kappa < U0:
                    best = None
                    for r in range(m, -1, -1):
                        for S in itertools.combinations(range(1, m + 1), r):
                            if not any(e[0] in S and e[1] in S for e in edges):
                                best = list(S); break
                        if best is not None:
                            break
                    hidden = best
                else:
                    hidden = list(range(1, m + 1))
                Dset = [i for i in range(1, m + 1) if i not in hidden]
                for bits in itertools.product([0, 1], repeat=len(Dset)):
                    known = dict(zip(Dset, bits))
                    p = {}
                    for i in range(1, m + 1):
                        if i in known:
                            p[('a', i)] = p[('b', i)] = F(known[i])
                    for e in edges:
                        hid = [i for i in e if i in hidden]
                        kn = [known[i] for i in e if i in known]
                        if 0 in kn:
                            p[('f', e)] = F(0)
                        elif not hid:
                            p[('f', e)] = F(1)
                        else:
                            p[('f', e)] = F(1, 2)
                    for i in hidden:
                        h = sum(1 for e in edges if i in e and any(known.get(j, 1) == 0 for j in e if j != i))
                        nonisolated = any(i in e for e in edges)
                        if kappa < B or not nonisolated:
                            pb = F(1, 2)
                        elif kappa < U0:
                            sgn = 1 if delta > 0 else (-1 if delta < 0 else 0)
                            pb = F(1, 2) + sgn * max(abs(delta) - kappa, 0)
                        else:
                            pb = F(1, 2) + max(C - kappa, 0) / 2
                        p[('b', i)] = pb
                        p[('a', i)] = F(1, 2) + F(h, 2 * W)
                    # b-indifference uses p_a; recompute p_a so that D_b = 0 exactly (the proof's choice)
                    good = True
                    for v in th:
                        D = sum(wt * p[u] for u, wt in w[v].items()) - th[v]
                        if p[v] > 0 and D < -kappa:
                            good = False
                        if p[v] < 1 and D > kappa:
                            good = False
                    # coverage
                    for v in th:
                        vals = set()
                        for x in itertools.product([0, 1], repeat=len(hidden)):
                            full = dict(known); full.update(dict(zip(hidden, x)))
                            if v[0] in 'ab':
                                vals.add(full[v[1]])
                            else:
                                vals.add(int(full[v[1][0]] and full[v[1][1]]))
                        if (1 in vals and p[v] == 0) or (0 in vals and p[v] == 1):
                            good = False
                    if not good:
                        ok2 = False
                        print(f"   report fails: m={m} E={edges} W={W} delta={delta} kappa={kappa} known={known}")
                    if kappa >= C and good:
                        # guaranteed mass vs 2^-g on this branch-independent design (all hidden, k=0)
                        g = 2 * m + len(edges)
                        worst = None
                        for x in itertools.product([0, 1], repeat=m):
                            mass = F(1)
                            for i in range(1, m + 1):
                                for v in [('a', i), ('b', i)]:
                                    mass *= p[v] if x[i - 1] else 1 - p[v]
                            for e in edges:
                                val = x[e[0] - 1] * x[e[1] - 1]
                                mass *= p[('f', e)] if val else 1 - p[('f', e)]
                            worst = mass if worst is None else min(worst, mass)
                        if worst != F(1, 2 ** g):
                            ok2 = False
                            print("   mass mismatch", m, edges, W, delta, kappa, worst)
check("Theorem 10: the proof's reports are kappa well-supported, cover every completion, and for kappa>=C with k=0 give mass 2^-g", ok2)

# (3) kappa >= C formula at budgets k: designs maximising induced edges, all branches, exact mass
print("(3) kappa >= C, budgets k")
ok3 = True
for (m, edges) in graphs:
    dmax = max(sum(1 for e in edges if i in e) for i in range(1, m + 1))
    W = 2 * dmax + 1
    for delta in [F(-1, 7), F(0), F(1, 7)]:
        C = F(1, 2) + delta
        kappa = C
        th, w, d = game(m, edges, W, delta)
        for k in range(0, m + 1):
            bestD = max(itertools.combinations(range(1, m + 1), k),
                        key=lambda D: sum(1 for e in edges if e[0] in D and e[1] in D))
            g = 2 * (m - k) + len(edges) - sum(1 for e in edges if e[0] in bestD and e[1] in bestD)
            hidden = [i for i in range(1, m + 1) if i not in bestD]
            worst_all = None
            for bits in itertools.product([0, 1], repeat=k):
                known = dict(zip(bestD, bits))
                p = {}
                for i in bestD:
                    p[('a', i)] = p[('b', i)] = F(known[i])
                for e in edges:
                    kn = [known[i] for i in e if i in known]
                    hid = [i for i in e if i in hidden]
                    p[('f', e)] = F(0) if 0 in kn else (F(1) if not hid else F(1, 2))
                for i in hidden:
                    h = sum(1 for e in edges if i in e and any(known.get(j, 1) == 0 for j in e if j != i))
                    p[('b', i)] = F(1, 2)
                    p[('a', i)] = F(1, 2) + F(h, 2 * W)
                for v in th:
                    D = sum(wt * p[u] for u, wt in w[v].items()) - th[v]
                    if (p[v] > 0 and D < -kappa) or (p[v] < 1 and D > kappa):
                        ok3 = False
                worst = None
                for x in itertools.product([0, 1], repeat=len(hidden)):
                    full = dict(known); full.update(dict(zip(hidden, x)))
                    mass = F(1)
                    for i in hidden:
                        for v in [('a', i), ('b', i)]:
                            mass *= p[v] if full[i] else 1 - p[v]
                    for e in edges:
                        if any(i in hidden for i in e):
                            val = full[e[0]] * full[e[1]]
                            mass *= p[('f', e)] if val else 1 - p[('f', e)]
                    worst = mass if worst is None else min(worst, mass)
                worst_all = worst if worst_all is None else min(worst_all, worst)
            if worst_all != F(1, 2 ** g):
                ok3 = False
                print("   kappa>=C mismatch", m, edges, delta, k, worst_all, g)
check("Theorem 10, kappa>=C: guaranteed mass of the proof's design equals 2^-g at every budget", ok3)
print("RESULT: " + ("PASS" if ok else "FAIL"))
