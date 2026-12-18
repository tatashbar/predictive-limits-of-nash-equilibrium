"""Theorem 12 (Section 14) and the claims of Section 15 (noisy records, logit revisions).

Checks, in exact rational arithmetic except where stated:
  1. the dynamics of Section 14: the limit is all zeros for s <= 0 and all ones for s > 0
     (n = 3, 5, 7; s on a grid of step 1/20);
  2. Theorem 12: the Nash equilibria are the two consensuses (where allowed) and the
     symmetric mix 1/2 - s on (-1/2, 1/2) (exact status enumeration, n = 3, 5); the worst
     target mass (1/2 - a)^n of the mixed branch on [-a, a]; the clipped product rule
     p = clip(1/2 + K s) has regret c(1 + 1/K) min(p, 1 - p) |p - 1/2|, with supremum
     c(1 + 1/K)/16 attained at s = 1/(4K), and worst product mass 2^-n; the lower bound
     c(1 + 1/K)/16 for 200 random K-Lipschitz product reports that agree on unique games
     (floating point, grid of step 1/8000, fixed seed). The regret of a player is the
     epsilon-Nash regret against the product of the others' marginals;
  3. Section 15, noisy readings: reporting the pure equilibrium indexed by the received
     string has loss 1 - prod(1 - eps_i) at every state, equal to the Bayes bound under
     the uniform prior (u <= 3);
  4. Section 15, logit revisions in the opening game (exact for rational e^(beta/2)): the
     distance between the laws from the two starts is rho^(k-1) and the midpoint loses
     half of it; the Gibbs law proportional to (e^beta, 1, 1, e^(beta/2)) is invariant;
     the formula for rho_beta and the joint limit e^-lambda/2 (floating point, beta = 60).
Standard library only.

Run from the repository root:  python3 -I -B code/known_order/continuity_and_noise.py
"""
import itertools
import math
import random
from fractions import Fraction as F

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


c = F(1, 2)


def clip(x):
    return min(max(x, F(0)), F(1))


# ---------------------------------------------------------------- dynamics of Section 14
good = True
for mh in [1, 2, 3]:
    n = 2 * mh + 1
    for s in [F(k, 20) for k in range(-20, 21)]:
        x = [1] * mh + [0] * (mh + 1)
        order = [mh] + [i for i in range(n) if i != mh]  # first update a zero, then round robin
        for rnd in range(4):
            for i in order:
                frac = F(sum(x) - x[i], n - 1)
                D = c * (frac - F(1, 2) + s)
                x[i] = 1 if D > 0 else (0 if D < 0 else x[i])
        exp = [1] * n if s > 0 else [0] * n
        if x != exp:
            good = False
check("Section 14 dynamics: limit all zeros for s<=0 and all ones for s>0 (n=3,5,7; s on a 1/20 grid)", good)

# ---------------------------------------------------------------- Nash equilibria of the symmetric game
def equilibria(n, s):
    """all Nash equilibria (exact) by status patterns; returns list of tuples (possibly with a free parameter -> flagged)"""
    b = (n - 1) * (F(1, 2) - s)
    out = []
    for pat in itertools.product([0, 1, 2], repeat=n):  # 2 = mixed
        M = [i for i in range(n) if pat[i] == 2]
        ones = sum(1 for i in range(n) if pat[i] == 1)
        if len(M) >= 2:
            # all mixers equal p with (|M|-1)p + ones = b
            p = (b - ones) / (len(M) - 1)
            if not (0 < p < 1):
                continue
            prof = [F(1) if pat[i] == 1 else (F(0) if pat[i] == 0 else p) for i in range(n)]
        elif len(M) == 1:
            if ones != b:
                continue
            # free parameter: test whether any pure player can be consistent (it cannot, see proof)
            free_ok = False
            for q in [F(k, 50) for k in range(1, 50)]:
                prof = [F(1) if pat[i] == 1 else (F(0) if pat[i] == 0 else q) for i in range(n)]
                if all((sum(prof) - prof[i] >= b if pat[i] == 1 else sum(prof) - prof[i] <= b) for i in range(n) if pat[i] != 2):
                    free_ok = True
            if free_ok:
                out.append('FREE')
            continue
        else:
            prof = [F(pat[i]) for i in range(n)]
        if all(((sum(prof) - prof[i] >= b) if pat[i] == 1 else (sum(prof) - prof[i] <= b) if pat[i] == 0
                else (sum(prof) - prof[i] == b)) for i in range(n)):
            out.append(tuple(prof))
    return out


good = True
for n in [3, 5]:
    for s in [F(k, 12) for k in range(-12, 13)]:
        eqs = set(equilibria(n, s))
        exp = set()
        if s <= F(1, 2):
            exp.add(tuple([F(0)] * n))
        if s >= -F(1, 2):
            exp.add(tuple([F(1)] * n))
        if -F(1, 2) < s < F(1, 2):
            exp.add(tuple([F(1, 2) - s] * n))
        if eqs != exp:
            good = False
            print("   NE mismatch", n, s, eqs)
check("Theorem 12 proof: equilibria are the two consensuses (where allowed) and the symmetric mix 1/2-s on (-1/2,1/2)", good)

# Nash risk of the mixed branch on [-a,a]
good = True
for n in [3, 5, 7]:
    for a in [F(1, 10), F(1, 4), F(9, 20)]:
        grid = [F(k, 40) * a for k in range(-40, 41)]
        worst = min(((F(1, 2) - s) ** n if s > 0 else (F(1, 2) + s) ** n) for s in grid)
        if worst != (F(1, 2) - a) ** n:
            good = False
check("mixed branch on [-a,a]: worst target mass (1/2-a)^n (exact on grids)", good)

# ---------------------------------------------------------------- regret of the clipped product rule
def regret_profile(ps, s):
    n = len(ps)
    worst = F(0)
    for i in range(n):
        mean = (sum(ps) - ps[i]) / (n - 1)
        D = c * (mean - F(1, 2) + s)
        # payoffs 1/2 + D/2 (action 1), 1/2 - D/2 (action 0); regret = best - expected
        exp = ps[i] * (F(1, 2) + D / 2) + (1 - ps[i]) * (F(1, 2) - D / 2)
        worst = max(worst, max(F(1, 2) + D / 2, F(1, 2) - D / 2) - exp)
    return worst


good = True
for K in [F(1), F(3, 2), F(2), F(5)]:
    for n in [3, 5]:
        sup = F(0)
        for k in range(-400, 401):
            s = F(k, 400)
            p = clip(F(1, 2) + K * s)
            rg = regret_profile([p] * n, s)
            formula = c * (1 + 1 / K) * min(p, 1 - p) * abs(p - F(1, 2))
            if rg != formula:
                good = False
            sup = max(sup, rg)
        # exact maximiser s = 1/(4K)
        s = 1 / (4 * K)
        p = clip(F(1, 2) + K * s)
        if regret_profile([p] * n, s) != c * (1 + 1 / K) / 16 or sup > c * (1 + 1 / K) / 16:
            good = False
check("clip rule: regret = c(1+1/K) min(p,1-p)|p-1/2| and sup = c(1+1/K)/16 attained at s=1/(4K)", good)
check("clip rule worst product mass 2^-n (at s=0) for K=2, n=3",
      min(min(clip(F(1, 2) + 2 * s) ** 3 if s > 0 else (1 - clip(F(1, 2) + 2 * s)) ** 3
              for s in [F(k, 100) for k in range(-100, 101)]), 1) == F(1, 8))

# lower bound on random K-Lipschitz product reports agreeing on unique games (numeric, grid, tolerance 1e-9)
random.seed(2)
good = True
for trial in range(200):
    K = random.choice([1.0, 1.5, 2.0, 4.0])
    n = random.choice([3, 5])
    funcs = []
    for i in range(n):
        lam = random.random()
        Kp = random.uniform(1.0, K)
        cen = random.uniform(-(0.5 - 0.5 / Kp), 0.5 - 0.5 / Kp)
        funcs.append((lam, Kp, cen))

    def marg(i, s):
        lam, Kp, cen = funcs[i]
        f1 = min(max(0.5 + K * s, 0.0), 1.0)
        f2 = min(max(0.5 + Kp * (s - cen), 0.0), 1.0)
        return (1 - lam) * f1 + lam * f2
    sup = 0.0
    for k in range(-4000, 4001):
        s = k / 8000
        ps = [marg(i, s) for i in range(n)]
        for i in range(n):
            mean = (sum(ps) - ps[i]) / (n - 1)
            D = 0.5 * (mean - 0.5 + s)
            sup = max(sup, abs(D) * ((1 - ps[i]) if D > 0 else ps[i]))
    if sup < 0.5 * (1 + 1 / K) / 16 - 1e-9:
        good = False
        print("   regret below bound", K, n, sup)
check("lower bound c(1+1/K)/16 holds for 200 random K-Lipschitz product reports (grid estimate of the sup)", good)

# ---------------------------------------------------------------- Section 15: noisy readings
good = True
for u in [1, 2, 3]:
    for trial in range(10):
        eps = [F(random.randint(0, 10), 20) for _ in range(u)]
        states = list(itertools.product([0, 1], repeat=u))
        def K_(x, z):
            r = F(1)
            for i in range(u):
                r *= (1 - eps[i]) if x[i] == z[i] else eps[i]
            return r
        target = 1 - math.prod([(1 - e) for e in eps])
        # MAP rule: report z itself; loss at state x = 1 - P(z = x)
        losses = [sum(K_(x, z) * (0 if z == x else 1) for z in states) for x in states]
        if any(l != target for l in losses):
            good = False
        # Bayes lower bound under uniform prior: best expected mass = sum_z max_x P(x,z)
        bayes = 1 - sum(max(F(1, 2 ** u) * K_(x, z) for x in states) for z in states)
        if bayes != target:
            good = False
check("noisy readings: MAP report has loss 1-prod(1-eps) at every state and equals the Bayes bound (uniform prior)", good)

# ---------------------------------------------------------------- Section 15: logit revisions in the opening game
def kernels(v):
    # v = e^{beta/2}; P(A | opponent A) = v^2/(v^2+1); P(A | opponent B) = 1/(1+v)
    return v * v / (v * v + 1), 1 / (1 + v)


def law_after(seq, start2, start1, v):
    sa, sb = kernels(v)
    law = {(start1, start2): F(1)}
    for who in seq:
        new = {}
        for (x1, x2), pr in law.items():
            opp = x2 if who == 1 else x1
            pa = sa if opp == 'A' else sb
            for act, q in [('A', pa), ('B', 1 - pa)]:
                key = (act, x2) if who == 1 else (x1, act)
                new[key] = new.get(key, 0) + pr * q
        law = new
    return law


def tv(p, q):
    keys = set(p) | set(q)
    return sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys) / 2


good = True
random.seed(4)
for v in [F(1), F(2), F(3), F(5, 2)]:
    sa, sb = kernels(v)
    rho = sa - sb
    for trial in range(30):
        L = random.randint(1, 8)
        seq = [1] + [random.choice([1, 2]) for _ in range(L - 1)]
        k = 1 + sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        p = law_after(seq, 'A', 'A', v)
        q = law_after(seq, 'B', 'A', v)
        if tv(p, q) != rho ** (k - 1):
            good = False
        mid = {key: (p.get(key, 0) + q.get(key, 0)) / 2 for key in set(p) | set(q)}
        if max(tv(mid, p), tv(mid, q)) != rho ** (k - 1) / 2:
            good = False
    # Gibbs law invariance
    pi = {('A', 'A'): v * v, ('A', 'B'): F(1), ('B', 'A'): F(1), ('B', 'B'): v}
    Z = sum(pi.values())
    pi = {k_: w / Z for k_, w in pi.items()}
    for who in [1, 2]:
        new = {}
        for (x1, x2), pr in pi.items():
            opp = x2 if who == 1 else x1
            pa = sa if opp == 'A' else sb
            for act, q in [('A', pa), ('B', 1 - pa)]:
                key = (act, x2) if who == 1 else (x1, act)
                new[key] = new.get(key, 0) + pr * q
        if new != pi:
            good = False
check("logit: TV between the two starts = rho^(k-1), midpoint loss = half; Gibbs law (e^b,1,1,e^(b/2)) invariant", good)
# rho formula equals 1/(1+e^-b) - 1/(1+e^(b/2))
good = True
for beta in [0.0, 0.5, 1.0, 3.0, 10.0]:
    v = math.exp(beta / 2)
    sa, sb = v * v / (v * v + 1), 1 / (1 + v)
    if abs((sa - sb) - (1 / (1 + math.exp(-beta)) - 1 / (1 + math.exp(beta / 2)))) > 1e-15:
        good = False
check("rho_beta formula", good)
# joint limit: (k-1) e^{-beta/2} -> lambda gives rho^(k-1) -> e^-lambda
good = True
for lam in [0.5, 1.0, 3.0]:
    beta = 60.0
    k = 1 + round(lam * math.exp(beta / 2))
    one_minus_rho = 1 / (1 + math.exp(beta)) + 1 / (1 + math.exp(beta / 2))  # exact identity for 1 - rho
    val = math.exp((k - 1) * math.log1p(-one_minus_rho))
    if abs(val - math.exp(-lam)) > 1e-6:
        good = False
    if abs(one_minus_rho * math.exp(beta / 2) - 1) > 1e-9:
        good = False
check("joint limit: risk -> e^-lambda/2 with 1-rho ~ e^-beta/2 (numeric, beta=60)", good)
print("RESULT: " + ("PASS" if ok else "FAIL"))
