"""Helper module, not a program: the best minimum target mass over Nash equilibria.

Binary threshold games: player v plays 1 if D_v(p) = sum_u w_uv p_u - theta_v > 0 and 0 if
D_v(p) < 0; at a Nash equilibrium D_v = 0 at mixing players, D_v >= 0 at players on 1 and
D_v <= 0 at players on 0. The targets are pure profiles. For every status pattern
compatible with positive mass on all targets the equilibrium set is a polytope, and the
objective (the least, over targets, of the sum of log probabilities) is concave; it is
maximized numerically (scipy: a linear program for an interior point, then SLSQP and a
Nelder-Mead pass on a null-space parametrization of the equality constraints); with a
single target that is a pure equilibrium the value is one at once (a mass cannot exceed
one). Floating point; used by early_nash_values.py, nash_values.py and
budgets_and_designs.py as a numerical cross-check with a stated tolerance. formula1_value
evaluates formula (1) of Theorem 6 numerically.
Needs numpy and scipy.
"""
import itertools
DEBUG = False
import math
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.linalg import null_space


def max_min_mass(players, theta, w, targets, tol=1e-9):
    """players: list of names; theta: dict; w: dict of dicts (symmetric); targets: list of dicts name->0/1.
    Returns (best mass, best profile) over Nash equilibria (0.0 if no equilibrium covers all targets)."""
    n = len(players)
    idx = {v: k for k, v in enumerate(players)}
    vary = [v for v in players if len(set(t[v] for t in targets)) > 1]
    fixed = [v for v in players if v not in vary]
    best = (0.0, None)
    for pat in itertools.product([0, 1], repeat=len(fixed)):
        mixed = set(vary) | {v for v, b in zip(fixed, pat) if b == 1}
        pure = {v: targets[0][v] for v, b in zip(fixed, pat) if b == 0}
        mv = [v for v in players if v in mixed]
        k = len(mv)
        col = {v: i for i, v in enumerate(mv)}
        # D_v(p) = sum_u w[v][u] p_u - theta_v ; p_u fixed for pure
        def Drow(v):
            row = np.zeros(k)
            const = -theta[v]
            for u, wt in w[v].items():
                if u in col:
                    row[col[u]] += wt
                else:
                    const += wt * pure[u]
            return row, const
        A_eq, b_eq, A_ub, b_ub = [], [], [], []
        for v in players:
            row, const = Drow(v)
            if v in mixed:
                A_eq.append(row); b_eq.append(-const)
            elif pure[v] == 1:   # D >= 0  ->  -row p <= const
                A_ub.append(-row); b_ub.append(const)
            else:                 # D <= 0  ->  row p <= -const
                A_ub.append(row); b_ub.append(-const)
        if k == 0:
            # fully pure pattern: an equilibrium iff every inequality holds; covers only a single target
            if all(bb >= -1e-12 for bb in b_ub) and len(targets) == 1:
                # a mass cannot exceed one: the pure target is an optimal report
                return (1.0, dict(pure))
            continue
        # LP: maximise eps with eps <= p <= 1-eps
        c = np.zeros(k + 1); c[-1] = -1
        Aub = [np.append(r, 0) for r in A_ub]
        bub = list(b_ub)
        for i in range(k):
            r = np.zeros(k + 1); r[i] = -1; r[-1] = 1; Aub.append(r); bub.append(0)
            r = np.zeros(k + 1); r[i] = 1; r[-1] = 1; Aub.append(r); bub.append(1)
        Aeq = [np.append(r, 0) for r in A_eq] if A_eq else None
        res = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.array(Aeq) if Aeq else None,
                      b_eq=np.array(b_eq) if Aeq else None, bounds=[(0, 1)] * k + [(0, 0.5)], method="highs")
        if res.status != 0 or res.x[-1] <= tol:
            continue
        p0 = res.x[:k]
        # objective: maximise s subject to s <= sum log p_v(J_v)
        tg = []
        for t in targets:
            tg.append([(col[v], t[v]) for v in mv])

        def logm(p, tl):
            s = 0.0
            for i, b in tl:
                q = p[i] if b == 1 else 1 - p[i]
                s += math.log(max(q, 1e-300))
            return s
        # parametrise the affine equality set: p = p0 + N z (avoids singular equality systems)
        if A_eq:
            N = null_space(np.array(A_eq))
        else:
            N = np.eye(k)
        q = N.shape[1]
        if q == 0:
            p = p0
        else:
            def P(x):
                return p0 + N @ x[:q]
            z0 = np.zeros(q)
            x0 = np.append(z0, min(logm(p0, tl) for tl in tg) - 1e-6)
            cons = [{'type': 'ineq', 'fun': (lambda x, tl=tl: logm(P(x), tl) - x[-1])} for tl in tg]
            cons.append({'type': 'ineq', 'fun': lambda x: P(x) - 1e-12})
            cons.append({'type': 'ineq', 'fun': lambda x: 1 - 1e-12 - P(x)})
            if A_ub:
                Au = np.array(A_ub); bu = np.array(b_ub)
                cons.append({'type': 'ineq', 'fun': lambda x: bu - Au @ P(x)})
            r = minimize(lambda x: -x[-1], x0, constraints=cons, method='SLSQP',
                         options={'maxiter': 1000, 'ftol': 1e-15})
            if DEBUG and not r.success:
                print("SLSQP:", r.message, k, q)
            # second method: Nelder-Mead on the concave objective min_J log mass, infeasible points rejected
            Au_ = np.array(A_ub) if A_ub else None
            bu_ = np.array(b_ub) if A_ub else None

            def negobj(z):
                pp = p0 + N @ z
                if np.min(pp) <= 0 or np.max(pp) >= 1:
                    return 1e6
                if Au_ is not None and np.max(Au_ @ pp - bu_) > 1e-12:
                    return 1e6
                return -min(logm(pp, tl) for tl in tg)
            cands = [p0]
            if r.success:
                cands.append(P(r.x))
            zbest = r.x[:q] if r.success else np.zeros(q)
            for rep in range(3):
                nm = minimize(negobj, zbest, method='Nelder-Mead',
                              options={'xatol': 1e-12, 'fatol': 1e-14, 'maxiter': 20000, 'maxfev': 40000})
                zbest = nm.x
            cands.append(p0 + N @ zbest)

            def score(pp):
                if np.min(pp) < 0 or np.max(pp) > 1:
                    return -1e300
                return min(logm(pp, tl) for tl in tg)
            p = max(cands, key=score)
        # verify feasibility of returned point
        feas = True
        if A_eq and np.max(np.abs(np.array(A_eq) @ p - np.array(b_eq))) > 1e-7:
            feas = False
        if A_ub and np.max(np.array(A_ub) @ p - np.array(b_ub)) > 1e-7:
            feas = False
        if not feas:
            p = p0
        val = math.exp(min(logm(p, tl) for tl in tg))
        if val > best[0]:
            prof = dict(pure)
            prof.update({v: p[col[v]] for v in mv})
            best = (val, prof)
    return best


def pair_project_game(m, edges, W, proj_threshold=None, proj_weights=None, b_threshold=None):
    """Pairs a_i,b_i (weight W) and projects f_e on b_i (unit weights by default)."""
    players, theta, w = [], {}, {}
    def add(v, th):
        players.append(v); theta[v] = th; w.setdefault(v, {})
    def link(u, v, x):
        w[u][v] = w[u].get(v, 0) + x; w[v][u] = w[v].get(u, 0) + x
    d = {i: 0 for i in range(1, m + 1)}
    for e in edges:
        for i in e:
            d[i] += (proj_weights[e][i] if proj_weights else 1)
    for i in range(1, m + 1):
        add(('a', i), W / 2)
        add(('b', i), (W + d[i]) / 2 if b_threshold is None else b_threshold[i])
        link(('a', i), ('b', i), W)
    for e in edges:
        add(('f', e), (len(e) - 0.5) if proj_threshold is None else proj_threshold[e])
        for i in e:
            link(('f', e), ('b', i), proj_weights[e][i] if proj_weights else 1)
    return players, theta, w


def target(m, edges, x):
    t = {}
    for i in range(1, m + 1):
        t[('a', i)] = t[('b', i)] = x[i - 1]
    for e in edges:
        t[('f', e)] = int(all(x[i - 1] for i in e))
    return t


def formula1_value(m, edges, W, xs):
    """Numerical value of formula (1) of Theorem 6 on a cell xs (list of feasible x), simple graph or hypergraph,
    unit project weights. Returns 0.0 when the positive-mass criterion of Theorem 6 fails."""
    from scipy.optimize import minimize as _min
    I = [i for i in range(1, m + 1) if len(set(x[i - 1] for x in xs)) > 1]
    fixed = {i: xs[0][i - 1] for i in range(1, m + 1) if i not in I}
    d = {i: sum(1 for e in edges if i in e) for i in range(1, m + 1)}
    r = {i: 0 for i in I}
    for e in edges:
        if any(fixed.get(j, 1) == 0 for j in e if j not in I):
            continue
        proj = [i for i in e if i in I]
        if len(proj) == 1:
            r[proj[0]] += 1
        if len(proj) >= 2:
            # varies iff all of proj can be one together in the cell
            if any(all(x[i - 1] for i in proj) for x in xs):
                return 0.0
    Js = sorted(set(tuple(x[i - 1] for i in I) for x in xs))
    k = len(I)
    if k == 0:
        return 1.0

    def L(i, b, t):
        A = 0.5 + (d[i] / 2 - r[i] * t) / W
        return (1 - A) * (1 - t) ** r[i] / 2 if b == 0 else A * t ** r[i] / 2

    def lg(tv, J):
        return sum(math.log(max(L(i, J[a], tv[a]), 1e-300)) for a, i in enumerate(I))
    best = -1e300
    for start in [0.5, 0.3, 0.4]:
        x0 = np.array([start] * k + [min(lg([start] * k, J) for J in Js)])
        cons = [{'type': 'ineq', 'fun': (lambda x, J=J: lg(x[:k], J) - x[-1])} for J in Js]
        res = _min(lambda x: -x[-1], x0, constraints=cons, method='SLSQP',
                   bounds=[(1e-9, 1 - 1e-9)] * k + [(None, None)], options={'maxiter': 500, 'ftol': 1e-15})
        best = max(best, min(lg(res.x[:k], J) for J in Js))
    return math.exp(best)
