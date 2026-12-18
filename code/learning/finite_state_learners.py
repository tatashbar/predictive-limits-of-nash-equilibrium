"""Theorem 28 and the paragraph "Stochastic rules with specified revision laws" (Section 32).

Part A, Theorem 28 (deterministic finite-state learners under hidden fair orders): in the
finite graph of states with transitions labelled by the activated player, a fair path from
a compatible start has eventual output a iff some strongly connected component of the
subgraph induced by output a, reachable from a compatible start, has an internal edge of
every label; nonconvergence of the output is attainable iff some reachable strongly
connected component of the full graph has internal edges of every label and an internal
edge that changes the output. Tested on 400 random deterministic systems (2 labels, 2 to 4
states, fixed seed) against an independent enumeration of ultimately periodic schedules
u v^omega (v contains every label, so the schedule is fair), simulated directly.

Part B, specified Markov revision laws: for a finite rational kernel P and d a common
multiple of the periods of all closed classes, P^{kd} converges; the action law converges
iff the d projected limits mu Pi P^l (0 <= l < d) coincide. Pi = lim P^{kd} is computed
exactly (stationary rows of the aperiodic closed classes of P^d, absorption probabilities
from the other states) on 300 random rational kernels (fixed seed) and compared with
floating-point powers P^(d 2^14) (tolerance 1e-9); the convergence test is compared with
floating-point laws at large times.
Exact rational arithmetic (fractions) except the floating-point comparisons. Standard
library only.

Run from the repository root:  python3 -I -B code/learning/finite_state_learners.py
"""

import itertools
import random
from fractions import Fraction as Fr
from math import gcd


def sccs(nodes, succ):
    # Tarjan, iterative enough for tiny graphs (recursion fine here)
    index, low, onstack, stack, out = {}, {}, set(), [], []
    counter = [0]

    def visit(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        onstack.add(v)
        for w in succ(v):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in onstack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = set()
            while True:
                w = stack.pop()
                onstack.discard(w)
                comp.add(w)
                if w == v:
                    break
            out.append(comp)

    for v in nodes:
        if v not in index:
            visit(v)
    return out


def reachable(starts, delta, labels):
    seen, todo = set(starts), list(starts)
    while todo:
        s = todo.pop()
        for l in labels:
            t = delta[s][l]
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return seen


def criterion(n, labels, delta, out, starts):
    reach = reachable(starts, delta, labels)
    limits = set()
    for a in set(out):
        nodes = [s for s in range(n) if out[s] == a]
        succ = lambda s: [delta[s][l] for l in labels if out[delta[s][l]] == a]
        for comp in sccs(nodes, succ):
            if not (comp & reach):
                continue
            labs = {l for s in comp for l in labels if delta[s][l] in comp}
            if labs == set(labels):
                limits.add(a)
    nonconv = False
    succ = lambda s: [delta[s][l] for l in labels]
    for comp in sccs(list(range(n)), succ):
        if not (comp & reach):
            continue
        labs = {l for s in comp for l in labels if delta[s][l] in comp}
        change = any(delta[s][l] in comp and out[delta[s][l]] != out[s]
                     for s in comp for l in labels)
        if labs == set(labels) and change:
            nonconv = True
    return limits, nonconv


def brute(n, labels, delta, out, starts, Lu, Lv):
    limits, nonconv = set(), False
    for lu in range(Lu + 1):
        for u in itertools.product(labels, repeat=lu):
            for lv in range(len(labels), Lv + 1):
                for v in itertools.product(labels, repeat=lv):
                    if set(v) != set(labels):
                        continue
                    for s0 in starts:
                        s = s0
                        for l in u:
                            s = delta[s][l]
                        # iterate v until the state at the start of v repeats
                        seen = {}
                        k = 0
                        while s not in seen:
                            seen[s] = k
                            s2 = s
                            for l in v:
                                s2 = delta[s2][l]
                            s = s2
                            k += 1
                        # recurrent block: from s, apply v repeatedly until back
                        outs = set()
                        s2 = s
                        while True:
                            for l in v:
                                outs.add(out[s2])
                                s2 = delta[s2][l]
                            outs.add(out[s2])
                            if s2 == s:
                                break
                        if len(outs) == 1:
                            limits.add(next(iter(outs)))
                        else:
                            nonconv = True
    return limits, nonconv


def main_transducer():
    rng = random.Random(20261218)
    labels = (0, 1)
    cases = 0
    for trial in range(400):
        n = rng.choice([2, 3, 4])
        nout = rng.choice([2, 3, 4])
        out = [rng.randrange(nout) for _ in range(n)]
        delta = [[rng.randrange(n) for _ in labels] for _ in range(n)]
        k = rng.randint(1, n)
        starts = rng.sample(range(n), k)
        # sufficient lengths: prefix n-1 reaches every reachable state; a closed walk
        # through one edge of each label and one change edge inside an SCC of size <= n
        # has length <= (|labels|+1)*n
        Lu = n - 1
        Lv = (len(labels) + 1) * n
        if n == 4:
            Lv = 10  # keeps the run short; still >= |labels|*n + 2
        c = criterion(n, labels, delta, out, starts)
        b = brute(n, labels, delta, out, starts, Lu, Lv)
        if n == 4 and c != b:
            # rerun with the full bound before declaring a failure
            b = brute(n, labels, delta, out, starts, Lu, (len(labels) + 1) * n)
        if c != b:
            print("MISMATCH", n, out, delta, starts, c, b)
            return False
        cases += 1
    print("Theorem 28: SCC criterion equals lasso enumeration on", cases,
          "random deterministic systems (2 labels, 2-4 states)")
    return True


# ---------------------------------------------------------------- Part B: Markov revision laws
def matmul(A, B):
    n, m, k = len(A), len(B[0]), len(B)
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def matpow(A, e):
    n = len(A)
    R = [[Fr(int(i == j)) for j in range(n)] for i in range(n)]
    while e:
        if e & 1:
            R = matmul(R, A)
        A = matmul(A, A)
        e >>= 1
    return R


def reach_sets(P):
    n = len(P)
    out = []
    for i in range(n):
        seen, todo = {i}, [i]
        while todo:
            s = todo.pop()
            for j in range(n):
                if P[s][j] != 0 and j not in seen:
                    seen.add(j)
                    todo.append(j)
        out.append(seen)
    return out


def closed_classes(P):
    R = reach_sets(P)
    cls, done = [], set()
    for i in range(len(P)):
        if i not in done and all(i in R[j] for j in R[i]):
            cls.append(sorted(R[i]))
            done |= R[i]
    return cls


def period(P, cl):
    # gcd of cycle lengths via BFS levels
    lvl = {cl[0]: 0}
    todo = [cl[0]]
    g = 0
    while todo:
        s = todo.pop()
        for j in cl:
            if P[s][j] != 0:
                if j not in lvl:
                    lvl[j] = lvl[s] + 1
                    todo.append(j)
                else:
                    g = gcd(g, lvl[s] + 1 - lvl[j])
    return g


def solve(A, b):
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[p] = M[p], M[c]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c] / M[c][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def stationary(Q):
    n = len(Q)
    A = [[Q[j][i] - (1 if i == j else 0) for j in range(n)] for i in range(n)]
    A[-1] = [Fr(1)] * n
    b = [Fr(0)] * (n - 1) + [Fr(1)]
    return solve(A, b)


def exact_limit(P):
    n = len(P)
    cls = closed_classes(P)
    d = 1
    for cl in cls:
        p = period(P, cl)
        d = d * p // gcd(d, p)
    Pd = matpow(P, d)
    sub = closed_classes(Pd)  # aperiodic closed classes of P^d
    Pi = [[Fr(0)] * n for _ in range(n)]
    rec = set()
    for cl in sub:
        Q = [[Pd[i][j] for j in cl] for i in cl]
        pi = stationary(Q)
        for i in cl:
            for k, j in enumerate(cl):
                Pi[i][j] = pi[k]
        rec |= set(cl)
    trans = [i for i in range(n) if i not in rec]
    if trans:
        A = [[(1 if a == b else 0) - Pd[a][b] for b in trans] for a in trans]
        for cl in sub:
            rhs = [sum(Pd[a][j] for j in cl) for a in trans]
            h = solve(A, rhs)
            for k, a in enumerate(trans):
                for j in cl:
                    # every row of the limit inside an aperiodic class is stationary
                    Pi[a][j] = h[k] * Pi[cl[0]][j]
    return d, Pi


def random_kernel(rng, n):
    P = []
    for i in range(n):
        k = rng.randint(1, min(3, n))
        supp = rng.sample(range(n), k)
        den = rng.choice([1, 2, 3, 4])
        cuts = sorted(rng.randint(1, den) for _ in range(k - 1))
        parts = [b - a for a, b in zip([0] + cuts, cuts + [den])]
        row = [Fr(0)] * n
        for s, p in zip(supp, parts):
            row[s] += Fr(p, den)
        if sum(row) != 1:
            row = [Fr(0)] * n
            row[supp[0]] = Fr(1)
        P.append(row)
    return P


def main_markov():
    rng = random.Random(11)
    ok = True
    nper = 0
    for trial in range(300):
        n = rng.randint(2, 6)
        P = random_kernel(rng, n)
        d, Pi = exact_limit(P)
        if d > 1:
            nper += 1
        Mf = [[float(x) for x in r] for r in matpow(P, d)]
        for _ in range(14):  # P^(d 2^14); more squarings only add rounding error
            Mf = [[sum(Mf[i][k] * Mf[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        ok &= all(abs(Mf[i][j] - float(Pi[i][j])) < 1e-9 for i in range(n) for j in range(n))
        # projected limits mu Pi P^l; convergence of the action law iff they coincide
        g = [rng.randrange(2) for _ in range(n)]
        mu = [Fr(0)] * n
        mu[rng.randrange(n)] = Fr(1)
        lims = []
        row = [sum(mu[i] * Pi[i][j] for i in range(n)) for j in range(n)]
        for l in range(d):
            lims.append(tuple(sum(row[j] for j in range(n) if g[j] == o) for o in (0, 1)))
            row = [sum(row[i] * P[i][j] for i in range(n)) for j in range(n)]
        # brute: float law at times t and t+1 for very large t multiple of d
        Mt = matpow(P, d * 64)
        mt = [[float(x) for x in r] for r in Mt]
        laws = []
        rowf = [sum(float(mu[i]) * mt[i][j] for i in range(n)) for j in range(n)]
        for l in range(d):
            laws.append(tuple(sum(rowf[j] for j in range(n) if g[j] == o) for o in (0, 1)))
            rowf = [sum(rowf[i] * float(P[i][j]) for i in range(n)) for j in range(n)]
        conv_exact = len(set(lims)) == 1
        conv_float = max(abs(laws[l][0] - laws[0][0]) for l in range(d)) < 1e-6
        ok &= conv_exact == conv_float or d == 1
    print("300 random rational kernels (%d with period > 1): exact lim P^{kd} equals float powers; "
          "the action-law convergence test agrees with large-time laws:" % nper, ok)
    return ok

if __name__ == "__main__":
    ok_a = main_transducer()
    ok_b = main_markov()
    print("RESULT: PASS" if (ok_a and ok_b) else "RESULT: FAIL")
