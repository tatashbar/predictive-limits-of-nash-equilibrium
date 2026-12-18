"""Theorem 27 (reversing the limits), Section 31, in double precision.

The weighted threshold network of Section 2 on N = 3 players (weights 2 and 1 on a path,
thresholds 3/2, 3/2, 1/4, no pure ties); logit revisions with inverse temperature beta at
the called player, payoff difference D_i(x)/L. Checks:
  (a) every single-player logit kernel preserves pi_beta, proportional to
      exp(beta Phi / L) (beta in {0, 1/2, 1, 2, 4});
  (b) for every start and every B-bounded word of length t (all of them; B = 3 and 4,
      t <= 11): TV(law_t, pi_beta) <= (1 - (2 s_beta)^N)^floor(t/B), hence the same bound
      for R_U(t, beta) since d_U(pi_beta) = 0;
  (c) the coupling bound of the reverse limit: the law at time t puts mass at least
      1 - t exp(-beta g) on the profile of the best-response path, with g the least
      |D_i|/L (all 3-bounded words of length 9, beta in {5, 10, 20}).
Floating point (tolerance 1e-12). Standard library only.

Run from the repository root:  python3 -I -B code/learning/logit_limits.py
"""
import itertools
import math

ok = True
N = 3
w = [[0, 2, 0], [2, 0, 1], [0, 1, 0]]
theta = [1.5, 1.5, 0.25]  # no pure ties: every D_i(x) is nonzero
L = max(abs(theta[i]) + sum(w[i]) for i in range(N))
states = list(itertools.product((0, 1), repeat=N))


def D(i, x):
    return sum(w[i][j] * x[j] for j in range(N)) - theta[i]


def Phi(x):
    return sum(w[i][j] * x[i] * x[j] for i in range(N) for j in range(i + 1, N)) - sum(theta[i] * x[i] for i in range(N))


g = min(abs(D(i, x)) / L for i in range(N) for x in states)
assert g > 0


def step(mu, i, beta):
    out = {x: 0.0 for x in states}
    for x, m in mu.items():
        if m == 0:
            continue
        p1 = 1.0 / (1.0 + math.exp(-beta * D(i, x) / L))
        y1 = list(x); y1[i] = 1
        y0 = list(x); y0[i] = 0
        out[tuple(y1)] += m * p1
        out[tuple(y0)] += m * (1 - p1)
    return out


def tv(a, b):
    return sum(abs(a[x] - b[x]) for x in states) / 2


def words(B, t):
    """All words of length t over range(N) whose every complete window of length
    B contains all players."""
    res = []
    def rec(wd):
        if len(wd) >= B and set(wd[-B:]) != set(range(N)):
            return
        if len(wd) == t:
            res.append(tuple(wd))
            return
        for i in range(N):
            rec(wd + [i])
    rec([])
    return res


for beta in [0.0, 0.5, 1.0, 2.0, 4.0]:
    Z = sum(math.exp(beta * Phi(x) / L) for x in states)
    pi = {x: math.exp(beta * Phi(x) / L) / Z for x in states}
    for i in range(N):
        if tv(step(pi, i, beta), pi) > 1e-13:
            ok = False
            print("pi not invariant", beta, i)
    s = 1.0 / (1.0 + math.exp(beta))
    worst_slack = float("inf")
    for B in (3, 4):
        for t in range(0, 12):
            bound = (1 - (2 * s) ** N) ** (t // B)
            for wd in words(B, t):
                for x0 in states:
                    mu = {x: (1.0 if x == x0 else 0.0) for x in states}
                    for i in wd:
                        mu = step(mu, i, beta)
                    dist = tv(mu, pi)
                    worst_slack = min(worst_slack, bound - dist)
                    if dist > bound + 1e-12:
                        ok = False
                        print("contraction bound fails", beta, B, t, wd, x0, dist, bound)
    print("beta=%.1f: invariance ok, contraction bound holds on all B-bounded words (B=3,4; t<=11), least slack %.3g" % (beta, worst_slack))

# (c) coupling with best responses
for beta in [5.0, 10.0, 20.0]:
    for wd in words(3, 9):
        for x0 in states:
            mu = {x: (1.0 if x == x0 else 0.0) for x in states}
            x = list(x0)
            for i in wd:
                mu = step(mu, i, beta)
                d = D(i, x)
                x[i] = 1 if d > 0 else 0
            err = 1 - mu[tuple(x)]
            if err > len(wd) * math.exp(-beta * g) + 1e-12:
                ok = False
                print("coupling bound fails", beta, wd, x0)
print("coupling bound t*exp(-beta g) holds on all 3-bounded words of length 9, g = %.4f" % g)
print("RESULT: PASS" if ok else "RESULT: FAIL")
