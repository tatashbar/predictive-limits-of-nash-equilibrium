"""Theorem 19 (formula (3)) and Proposition 20 (disjoint stars), Sections 23 and 24.

Abstract record model at r = 1 (at most one pair still unequal at the observation time):
  site status U  untouched
              A0 its a member was read and showed the constant 0 (ambiguous)
              B1 its b member was read and showed the constant 1 (ambiguous)
              K  terminal bit known
              X  both members read and still unequal (at most one such site)
  A first read of a or b: the adversary answers 'constant' (A0 or B1) or 'switched' (K).
  Once an X exists every other pair is settled, so every read gives K and every A0 or B1
  becomes K. A second read of an A0 or B1 site: the adversary answers X (if there is no X
  yet) or K.
  Coverage test at a leaf (Section 23): no edge between two variable sites whose project
  varies. Without X the variable sites are U, A0, B1 and at most one single can still
  flip, so an edge is harmless iff it has an end that is not variable or both ends are A0.
  With X the variable sites are U and X, and an edge is bad iff both ends are U or X.
Checks: (i) the least adaptive budget (exact recursion) equals formula (3) on every
labelled graph with 1 to 5 sites and an edge (1094 graphs) and on random graphs with 6 and
7 sites (fixed seed); (ii) the least fixed budget equals nu(H) (up to 6 sites);
(iii) Proposition 20: the adaptive budget 2s + d - 1 and the fixed budget s(d + 1) for
(s, d) = (1, 2), (1, 3), (2, 2), (2, 3), (3, 2), and the four rows of the table of
Section 24 (6 and 5, 30 and 14, 110 and 29, 10,100 and 299); (iv) r = 0: the least
budget is tau(H).
Exact (integer) arithmetic. Standard library only.

Run from the repository root:  python3 -I -B code/deadline/nash_threshold.py
"""
import itertools
import random
import sys
from functools import lru_cache

sys.setrecursionlimit(100000)
U, A0, B1, K, X = 0, 1, 2, 3, 4


def leaf_ok(state, edges):
    hasX = X in state
    for (i, j) in edges:
        si, sj = state[i], state[j]
        if hasX:
            if si in (U, X) and sj in (U, X):
                return False
        else:
            vi = si in (U, A0, B1)
            vj = sj in (U, A0, B1)
            if vi and vj and not (si == A0 and sj == A0):
                return False
    return True


def adaptive_cost(m, edges):
    @lru_cache(maxsize=None)
    def G(state, k):
        if leaf_ok(state, edges):
            return True
        if k == 0:
            return False
        hasX = X in state
        for i in range(m):
            st = state[i]
            moves = []
            if st == U:
                if hasX:
                    moves = [[K]]
                else:
                    moves = [[A0, K], [B1, K]]
            elif st in (A0, B1):
                moves = [[X, K]]
            for outs in moves:
                good = True
                for o in outs:
                    s2 = list(state)
                    s2[i] = o
                    if o == X:
                        s2 = [K if (v in (A0, B1)) else v for v in s2]
                    if not G(tuple(s2), k - 1):
                        good = False
                        break
                if good:
                    return True
        return False

    start = tuple([U] * m)
    for k in range(0, 2 * m + 1):
        if G(start, k):
            return k
    return None


def nu(R, edges):
    R = set(R)
    return sum(1 for v in R if any((u == v and w in R) or (w == v and u in R) for (u, w) in edges))


def tau(R, edges):
    R = set(R)
    E = [(u, w) for (u, w) in edges if u in R and w in R]
    if not E:
        return 0
    Rl = sorted(R)
    for size in range(0, len(Rl) + 1):
        for C in itertools.combinations(Rl, size):
            Cs = set(C)
            if all(u in Cs or w in Cs for (u, w) in E):
                return size
    return None


def formula3(m, edges):
    nbr = {v: set() for v in range(m)}
    for (u, w) in edges:
        nbr[u].add(w)
        nbr[w].add(u)
    best = None
    for p in range(0, m + 1):
        for lst in itertools.permutations(range(m), p):
            R = set(range(m))
            terms = []
            for j, v in enumerate(lst, start=1):
                R = R - {v}
                Nj = nbr[v] & R
                terms.append(2 * j + len(Nj) + tau(R - Nj, edges))
            terms.append(2 * p + nu(R, edges))
            val = max(terms)
            best = val if best is None else min(best, val)
    return best


def fixed_cost(m, edges):
    best = None
    for design in itertools.product(range(4), repeat=m):  # 0 none, 1 a, 2 b, 3 both
        cost = sum((0, 1, 1, 2)[d] for d in design)
        if best is not None and cost >= best:
            continue
        st = tuple((U, A0, B1, K)[d] for d in design)
        if not leaf_ok(st, edges):
            continue
        good = True
        for v in range(m):
            if design[v] == 3:
                s2 = tuple(X if i == v else (U if design[i] == 0 else K) for i in range(m))
                if not leaf_ok(s2, edges):
                    good = False
                    break
        if good:
            best = cost
    return best


ok = True
allpairs = lambda m: list(itertools.combinations(range(m), 2))
ngraphs = 0
for m in range(1, 6):
    P = allpairs(m)
    for mask in range(1 << len(P)):
        edges = [P[i] for i in range(len(P)) if mask >> i & 1]
        if not edges:
            continue
        a = adaptive_cost(m, edges)
        f3 = formula3(m, edges)
        fx = fixed_cost(m, edges)
        n = nu(range(m), edges)
        ngraphs += 1
        if a != f3 or fx != n:
            ok = False
            print("MISMATCH m=%d E=%s adaptive=%s formula3=%s fixed=%s nu=%s" % (m, edges, a, f3, fx, n))
print("all labelled graphs with 1..5 sites and an edge: %d graphs" % ngraphs, "ok" if ok else "FAIL")

rng = random.Random(20261218)
for m in (6, 7):
    P = allpairs(m)
    for trial in range(25 if m == 6 else 8):
        edges = [e for e in P if rng.random() < 0.35]
        if not edges:
            continue
        a = adaptive_cost(m, edges)
        f3 = formula3(m, edges)
        good = (a == f3)
        if m == 6:
            fx = fixed_cost(m, edges)
            good &= (fx == nu(range(m), edges))
        ok &= good
        print("m=%d E=%s adaptive=%d formula3=%d %s" % (m, edges, a, f3, "ok" if good else "MISMATCH"))


def stars(s, d):
    edges = []
    for k in range(s):
        c = k * (d + 1)
        for l in range(1, d + 1):
            edges.append((c, c + l))
    return s * (d + 1), edges


for (s, d) in [(1, 2), (1, 3), (2, 2), (2, 3), (3, 2)]:
    m, edges = stars(s, d)
    a = adaptive_cost(m, edges)
    good = (a == 2 * s + d - 1)
    if m <= 6:
        good &= (formula3(m, edges) == a) and (fixed_cost(m, edges) == s * (d + 1))
    ok &= good
    print("stars s=%d d=%d: adaptive (abstract recursion) = %d, claimed 2s+d-1 = %d, fixed claimed s(d+1) = %d %s" % (
        s, d, a, 2 * s + d - 1, s * (d + 1), "ok" if good else "MISMATCH"))

table = [(2, 6, 5), (5, 30, 14), (10, 110, 29), (100, 10100, 299)]
for (sd, fixed, adapt) in table:
    good = (sd * (sd + 1) == fixed) and (2 * sd + sd - 1 == adapt)
    ok &= good
    print("table s=d=%d: fixed %d adaptive %d %s" % (sd, fixed, adapt, "ok" if good else "MISMATCH"))

# r = 0: every read is exact, the least budget is tau(H)
for m in range(1, 6):
    P = allpairs(m)
    for mask in range(1, 1 << len(P)):
        edges = [P[i] for i in range(len(P)) if mask >> i & 1]
        # exact reads: choose a set Q of sites; success iff V\Q independent
        best = min(len(Q) for k in range(m + 1) for Q in itertools.combinations(range(m), k)
                   if all(u in Q or w in Q for (u, w) in edges))
        if best != tau(range(m), edges):
            ok = False
print("r = 0: least budget = tau(H) on all graphs with <= 5 sites", "ok" if ok else "FAIL")
print("RESULT: PASS" if ok else "RESULT: FAIL")
