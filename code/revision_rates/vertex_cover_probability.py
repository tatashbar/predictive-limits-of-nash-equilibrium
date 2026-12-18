"""Theorem 24 (a vertex-cover probability, Section 28) and Proposition 26 (clipped product formula, Section 30).

Network: pairs (a_i, b_i) with weight W, thresholds W/2 and (W + d_i)/2; one project per
hyperedge e with unit links to the b_i and threshold |e| - 1/2. Mixed strategies are
independent marginals; the payoff gain of a threshold player is linear, so the expected
gain is D at the marginal vector. Target law: independent terminal bits with
P(bit i = 1) = p_i in [e_i, 1 - e_i]; the terminal profile of w is a_i = b_i = w_i,
f_e = prod_{i in e} w_i.
Checks, in exact rational arithmetic except where stated, on six hypergraphs with six
random endpoint vectors each (fixed seed):
  1. the report of the lower bound is an equilibrium and its worst overlap is at least
     min{C(e), c_*}; random equilibria of the classification of Proposition 26 (each
     verified to be an equilibrium by exact best-response tests) never exceed C(e), and the
     expression of Proposition 26 equals their directly computed worst overlap;
  2. the maximum of the expression of Proposition 26 over a grid of the project
     probabilities t (t in {0, 1/2, 1}; a lower estimate of the exact value) lies in
     [min{C, c_*}, C], and equals C when C <= c_*;
  3. three cases in the regime C(e) <= c_*: the all-mixed report attains C(e), and so does
     the maximum over a grid of step 1/4 of the project probabilities;
  4. equalizing the project probabilities at a site never lowers a target atom (AM-GM);
  5. the expansion 1 - R_N = n_tau eps^tau + O(eps^(tau+1)) (sympy; n_tau = number of minimum covers) and the star formula
     C(eps) = eps + (1 - eps) eps^d;
  6. every labelled graph with 1 to 4 sites (75 graphs, the edges as projects) at the common
     endpoint 1/65536: on the 71 graphs with an edge C(e) <= c_* and the report of the lower
     bound attains C(e) exactly; on the edgeless graphs its worst overlap lies in
     [min{C, c_*}, C]; 20 random equilibria of the classification per graph never exceed C(e).
Needs sympy.

Run from the repository root:  python3 -I -B code/revision_rates/vertex_cover_probability.py
"""
import itertools
import random
from fractions import Fraction as Fr

import sympy as sp

ok = True
rng = random.Random(24)


def is_equilibrium(m, E, W, pa, pb, pf):
    d = [sum(1 for e in E if i in e) for i in range(m)]
    def check(p, D):
        if 0 < p < 1:
            return D == 0
        if p == 1:
            return D >= 0
        return D <= 0
    for i in range(m):
        if not check(pa[i], W * pb[i] - Fr(W, 2)):
            return False
        Db = W * pa[i] + sum(pf[k] for k, e in enumerate(E) if i in e) - Fr(W + d[i], 2)
        if not check(pb[i], Db):
            return False
    for k, e in enumerate(E):
        if not check(pf[k], sum(pb[i] for i in e) - (len(e) - Fr(1, 2))):
            return False
    return True


def atom_masses(m, E, pa, pb, pf):
    out = {}
    for w in itertools.product((0, 1), repeat=m):
        v = Fr(1)
        for i in range(m):
            v *= (pa[i] * pb[i]) if w[i] else ((1 - pa[i]) * (1 - pb[i]))
        for k, e in enumerate(E):
            on = all(w[i] for i in e)
            v *= pf[k] if on else 1 - pf[k]
        out[w] = v
    return out


def target(p):
    out = {}
    for w in itertools.product((0, 1), repeat=len(p)):
        v = Fr(1)
        for i, b in enumerate(w):
            v *= p[i] if b else 1 - p[i]
        out[w] = v
    return out


def worst_overlap(rep, e):
    m = len(e)
    best = None
    for c in itertools.product(*[(ei, 1 - ei) for ei in e]):
        T = target(c)
        ov = sum(min(rep[w], T[w]) for w in T)
        best = ov if best is None else min(best, ov)
    return best


def C_of(m, E, e):
    tot = Fr(0)
    for S in itertools.product((0, 1), repeat=m):
        if all(any(S[i] for i in ed) for ed in E):
            v = Fr(1)
            for i in range(m):
                v *= e[i] if S[i] else 1 - e[i]
            tot += v
    return tot


def report_from(m, E, W, J, z, tvec):
    """Equilibrium of Proposition 26's classification with equal project
    probability t_i at the projects whose only mixed input is i."""
    d = [sum(1 for e in E if i in e) for i in range(m)]
    pb = [Fr(1, 2) if i in J else Fr(z[i]) for i in range(m)]
    pf = []
    for e in E:
        if any((i not in J) and z[i] == 0 for i in e):
            pf.append(Fr(0))
            continue
        mixed = [i for i in e if i in J]
        if len(mixed) == 0:
            pf.append(Fr(1))
        elif len(mixed) >= 2:
            pf.append(Fr(0))
        else:
            pf.append(tvec[mixed[0]])
    pa = []
    for i in range(m):
        if i in J:
            s = sum(pf[k] for k, e in enumerate(E) if i in e)
            pa.append(Fr(1, 2) + (Fr(d[i], 2) - s) / W)
        else:
            pa.append(pb[i])
    return pa, pb, pf


def formula26_inner(m, E, W, J, z, tvec, e):
    """Proposition 26's expression for fixed J, z, t (symmetric intervals)."""
    d = [sum(1 for ed in E if i in ed) for i in range(m)]
    Jl = sorted(J)
    F = []
    r = {i: 0 for i in Jl}
    for ed in E:
        if any((i not in J) and z[i] == 0 for i in ed):
            continue
        proj = [i for i in ed if i in J]
        if len(proj) >= 2:
            F.append(set(proj))
        elif len(proj) == 1:
            r[proj[0]] += 1
    az = Fr(1)
    for i in range(m):
        if i not in J:
            az *= e[i]  # l_i^{z_i} (1-u_i)^{1-z_i} with l = e, u = 1 - e
    def L(i, b, t):
        A = Fr(1, 2) + (Fr(d[i], 2) - r[i] * t) / W
        return (1 - A) * (1 - t) ** r[i] / 2 if b == 0 else A * t ** r[i] / 2
    # report masses of the admissible sets D (independent of the corner), computed once
    Lval = {(i, b): L(i, b, tvec[i]) for i in Jl for b in (0, 1)}
    terms = []
    for bits in itertools.product((0, 1), repeat=len(Jl)):
        Dset = {Jl[k] for k in range(len(Jl)) if bits[k]}
        if any(f <= Dset for f in F):
            continue
        rep = Fr(1)
        for i in Jl:
            rep *= Lval[(i, 1 if i in Dset else 0)]
        terms.append((Dset, rep))
    best = None
    for corner in itertools.product(*[(e[i], 1 - e[i]) for i in Jl]):
        pc = dict(zip(Jl, corner))
        tot = Fr(0)
        for Dset, rep in terms:
            tm = az
            for i in Jl:
                tm *= pc[i] if i in Dset else 1 - pc[i]
            tot += min(rep, tm)
        best = tot if best is None else min(best, tot)
    return best


hypergraphs = [
    (3, [(0, 1), (1, 2)]),
    (3, [(0, 1), (1, 2), (0, 2)]),
    (4, [(0, 1), (0, 2), (0, 3)]),
    (3, [(0, 1, 2)]),
    (4, [(0, 1, 2), (2, 3)]),
    (2, [(0, 1)]),
]
egrid = [Fr(1, 100), Fr(1, 20), Fr(1, 10), Fr(1, 5), Fr(1, 3), Fr(1, 2)]
ncheck = 0
for (m, E) in hypergraphs:
    d = [sum(1 for e in E if i in e) for i in range(m)]
    W = 2 * max(d) + 1
    cstar = Fr(1)
    for i in range(m):
        cstar *= Fr(1) - Fr(d[i], W)
    cstar /= 4 ** m
    for trial in range(6):
        e = [rng.choice(egrid) for _ in range(m)]
        C = C_of(m, E, e)
        # lower-bound report of Theorem 24
        pa = [Fr(1, 2) + Fr(d[i], 2 * W) for i in range(m)]
        pb = [Fr(1, 2)] * m
        pf = [Fr(0)] * len(E)
        assert is_equilibrium(m, E, W, pa, pb, pf)
        low = worst_overlap(atom_masses(m, E, pa, pb, pf), e)
        good = low >= min(C, cstar)
        # random equilibria of the classification never beat C(e); the formula of Proposition 26 = direct value
        best_seen = low
        for rep_trial in range(12):
            J = {i for i in range(m) if rng.random() < 0.6}
            z = [rng.choice((0, 1)) for _ in range(m)]
            tvec = {i: Fr(rng.randint(0, 8), 8) for i in range(m)}
            pa, pb, pf = report_from(m, E, W, J, z, tvec)
            if not is_equilibrium(m, E, W, pa, pb, pf):
                good = False
                print("classification produced a non-equilibrium", m, E, J, z)
                continue
            direct = worst_overlap(atom_masses(m, E, pa, pb, pf), e)
            f26 = formula26_inner(m, E, W, J, z, tvec, e)
            good &= (direct == f26) and direct <= C
            best_seen = max(best_seen, direct)
        # grid maximisation of Proposition 26 (lower estimate of the exact value)
        grid_best = Fr(0)
        tg = [Fr(0), Fr(1, 2), Fr(1)]
        for Jbits in itertools.product((0, 1), repeat=m):
            J = {i for i in range(m) if Jbits[i]}
            for z in itertools.product((0, 1), repeat=m):
                if any(z[i] for i in J):
                    continue
                for tt in itertools.product(tg, repeat=len(J)):
                    tvec = dict(zip(sorted(J), tt))
                    v = formula26_inner(m, E, W, J, z, tvec, e)
                    grid_best = max(grid_best, v)
        good &= min(C, cstar) <= grid_best <= C
        if C <= cstar:
            good &= (grid_best == C)
        ncheck += 1
        if not good:
            ok = False
            print("FAIL", m, E, e, C, cstar, low, grid_best)
print("Theorem 24 bounds and Proposition 26 = direct overlap on %d cases" % ncheck, "ok" if ok else "FAIL")

# the equality regime C(e) <= c_*: the all-mixed report is optimal and 1 - R_N = C(e)
for (m, E, e) in [(2, [(0, 1)], [Fr(1, 100), Fr(1, 100)]), (3, [(0, 1), (1, 2)], [Fr(1, 1000)] * 3),
                  (3, [(0, 1, 2)], [Fr(1, 10000), Fr(1, 5000), Fr(1, 2000)])]:
    d = [sum(1 for ed in E if i in ed) for i in range(m)]
    W = 2 * max(d) + 1
    cstar = Fr(1)
    for i in range(m):
        cstar *= Fr(1) - Fr(d[i], W)
    cstar /= 4 ** m
    C = C_of(m, E, e)
    pa = [Fr(1, 2) + Fr(d[i], 2 * W) for i in range(m)]
    low = worst_overlap(atom_masses(m, E, pa, [Fr(1, 2)] * m, [Fr(0)] * len(E)), e)
    grid_best = Fr(0)
    for Jbits in itertools.product((0, 1), repeat=m):
        J = {i for i in range(m) if Jbits[i]}
        for z in itertools.product((0, 1), repeat=m):
            if any(z[i] for i in J):
                continue
            for tt in itertools.product([Fr(k, 4) for k in range(5)], repeat=len(J)):
                grid_best = max(grid_best, formula26_inner(m, E, W, J, z, dict(zip(sorted(J), tt)), e))
    good = C <= cstar and low == C and grid_best == C
    ok &= good
    print("equality regime E=%s: C=%s <= c_*=%s, all-mixed report attains C, grid optimum = C %s" % (
        E, C, cstar, "ok" if good else "FAIL"))

# unequal project probabilities at one site are weakly dominated atom by atom (AM-GM step)
amgm_ok = True
m, E = 3, [(0, 1), (0, 2)]
W = 5
J = {0}
z = [None, 1, 1]
for trial in range(20):
    q1, q2 = Fr(rng.randint(0, 10), 10), Fr(rng.randint(0, 10), 10)
    d0 = 2
    pa0 = Fr(1, 2) + (Fr(d0, 2) - q1 - q2) / W
    pa = [pa0, Fr(1), Fr(1)]
    pb = [Fr(1, 2), Fr(1), Fr(1)]
    unequal = atom_masses(m, E, pa, pb, [q1, q2])
    tbar = (q1 + q2) / 2
    equal = atom_masses(m, E, pa, pb, [tbar, tbar])
    for w in [(0, 1, 1), (1, 1, 1)]:
        if equal[w] < unequal[w]:
            ok = False
            amgm_ok = False
            print("AM-GM step fails", q1, q2, w)
print("equalising the project probabilities at a site never lowers a target atom", "ok" if amgm_ok else "FAIL")

# expansion 1 - R_N = n_tau eps^tau + O(eps^(tau+1)) and the star formula
eps = sp.symbols("eps", positive=True)
for (m, E) in hypergraphs + [(5, [(0, 1), (0, 2), (0, 3), (0, 4)])]:
    Cs = 0
    covers = []
    for S in itertools.product((0, 1), repeat=m):
        if all(any(S[i] for i in ed) for ed in E):
            Cs += eps ** sum(S) * (1 - eps) ** (m - sum(S))
            covers.append(sum(S))
    tau = min(covers)
    b = covers.count(tau)
    lead = sp.limit(sp.expand(Cs) / eps ** tau, eps, 0)
    good = (lead == b)
    if E == [(0, 1), (0, 2), (0, 3), (0, 4)] or E == [(0, 1), (0, 2), (0, 3)]:
        dd = len(E)
        good &= sp.simplify(Cs - (eps + (1 - eps) * eps ** dd)) == 0
    ok &= good
    print("C(eps) for E=%s: tau=%d b=%d leading coefficient %s %s" % (E, tau, b, lead, "ok" if good else "FAIL"))


# 6. every labelled graph with 1 to 4 sites (75 graphs; the edges are the projects), common
# endpoint e_i = 1/65536: the report of the lower bound is an equilibrium; on the 71 graphs with
# an edge C(e) <= c_* and its worst overlap equals C(e) exactly (the value of Theorem 24 in the
# equality regime); on the four edgeless graphs it lies in [min{C, c_*}, C]; 20 random
# equilibria of the classification of Proposition 26 per graph never exceed C(e).
rng75 = random.Random(75)
e0 = Fr(1, 65536)
n75 = n_eq = 0
good75 = True
for m in range(1, 5):
    P = list(itertools.combinations(range(m), 2))
    for mask in range(1 << len(P)):
        E = [P[i] for i in range(len(P)) if mask >> i & 1]
        n75 += 1
        d = [sum(1 for ed in E if i in ed) for i in range(m)]
        W = 2 * max(d + [0]) + 1
        cstar = Fr(1)
        for i in range(m):
            cstar *= Fr(1) - Fr(d[i], W)
        cstar /= 4 ** m
        e = [e0] * m
        C = C_of(m, E, e)
        pa = [Fr(1, 2) + Fr(d[i], 2 * W) for i in range(m)]
        pb = [Fr(1, 2)] * m
        pf = [Fr(0)] * len(E)
        good75 &= is_equilibrium(m, E, W, pa, pb, pf)
        low = worst_overlap(atom_masses(m, E, pa, pb, pf), e)
        if E:
            good75 &= C <= cstar and low == C
            n_eq += 1
        else:
            good75 &= min(C, cstar) <= low <= C
        for trial in range(20):
            J = {i for i in range(m) if rng75.random() < 0.6}
            z = [rng75.choice((0, 1)) for _ in range(m)]
            tvec = {i: Fr(rng75.randint(0, 8), 8) for i in range(m)}
            pa2, pb2, pf2 = report_from(m, E, W, J, z, tvec)
            if not is_equilibrium(m, E, W, pa2, pb2, pf2):
                good75 = False
                continue
            good75 &= worst_overlap(atom_masses(m, E, pa2, pb2, pf2), e) <= C
ok &= good75
print("all %d labelled graphs with 1 to 4 sites at e_i = 1/65536: lower-bound report attains C(e) exactly on the %d graphs"
      " with an edge; 20 random classified equilibria per graph stay below C(e)" % (n75, n_eq), "ok" if good75 else "FAIL")
print("RESULT: PASS" if ok else "RESULT: FAIL")
