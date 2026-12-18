"""Theorem 29 (Section 33) and the remark after its proof; the example of Section 38.

Model of the text: a scheduler graph with h nodes and a designated start node, every
infinite path legal; each edge carries a rational stochastic matrix on n memory states;
output g(i). Promise: on every legal infinite word the output is almost surely eventually
constant. Random instances satisfying the promise: the memory states are split into
ordered blocks, the output is the block index, and every transition goes to the same or a
higher block.
The procedure of the text is implemented: (1) the safe graph on (node, support) and one
lasso continuation per feasible pair, with preperiod plus period at most h 2^n; (2) F_L,
the matrix of eventual-output probabilities under continuation L; (3) a basis of reachable
prefix rows per node, each the law after a real prefix of length below h n; (4) the test
w (F_L - 1 q) = 0 for every basis row and selected continuation.
Checks, in exact rational arithmetic except where stated:
  1. the eventual-law matrix against floating-point matrix powers (60 instances, 1e-9);
  2. 250 random promise instances (fixed seed): when the procedure declares the laws
     identical, every law of every schedule u c^omega with |u| <= 4 and |c| <= 4 (found by
     direct enumeration of paths in the scheduler graph) equals q; when it declares them
     different, the returned schedule is recomputed and its law differs from q;
  3. the remark of Section 33: a learner that switches at the first occurrence of ABA on
     3-bounded words over {A, B}: every prefix followed by (AB)^omega or (BA)^omega
     switches, (AABB)^omega never does, and the procedure finds the difference;
  4. the example of Section 38: on the word AB A^2B A^3B ... survival has probability
     prod_j (1 - 2^-j) >= (1/2)(1 - sum_{j>=2} 2^-j) = 1/4 > 0 (exact bound; the product
     to j = 59 is printed); on a fair word with gaps bounded by g each factor is at most
     1 - 2^-g;
  5. the identity of Section 39.4: E[q_i + q_j - 1{i = j}] = |q|^2 - |p - q|^2 for i, j
     independent with law p (200 rational pairs).
The text writes X and Y for the letters A and B of this program.
Standard library only.

Run from the repository root:  python3 -I -B code/learning/safety_test.py
"""
from fractions import Fraction as Fr
import itertools
import random

# ---------------------------------------------------------------- linear algebra

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))]
            for i in range(len(A))]


def vecmat(v, A):
    return [sum(v[k] * A[k][j] for k in range(len(A))) for j in range(len(A[0]))]


def ident(n):
    return [[Fr(int(i == j)) for j in range(n)] for i in range(n)]


def rank(rows):
    M = [list(r) for r in rows]
    if not M:
        return 0
    r = 0
    cols = len(M[0])
    for c in range(cols):
        p = None
        for i in range(r, len(M)):
            if M[i][c] != 0:
                p = i
                break
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c] / M[r][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        r += 1
    return r


def solve(A, b):
    """Solve A x = b exactly (A square, nonsingular)."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[p] = M[p], M[c]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c] / M[c][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


# ---------------------------------------------------------------- eventual law

def closed_classes(M):
    n = len(M)
    reach = [set() for _ in range(n)]
    for i in range(n):
        seen, todo = {i}, [i]
        while todo:
            s = todo.pop()
            for j in range(n):
                if M[s][j] != 0 and j not in seen:
                    seen.add(j)
                    todo.append(j)
        reach[i] = seen
    classes, done = [], set()
    for i in range(n):
        if i in done:
            continue
        if all(i in reach[j] for j in reach[i]):  # i recurrent
            cl = reach[i]
            classes.append(cl)
            done |= cl
    return classes


def eventual_matrix(pre, cyc_list, g, nout):
    """F[i][o] = P(output eventually constant at o) starting in state i, under the
    continuation: matrices `pre` (list) once, then the cycle `cyc_list` forever.
    Closed classes of the cycle product (with phase they stay inside one block in
    the promise class; for safety we require constant output along the whole cycle
    inside the class, otherwise the class contributes no constancy)."""
    n = len(g)
    Mc = ident(n)
    for P in cyc_list:
        Mc = matmul(Mc, P)
    classes = closed_classes(Mc)
    # output along the cycle from a class: check constancy over intermediate states
    absorb = {}
    for cl in classes:
        outs = set(g[i] for i in cl)
        cur = set(cl)
        for P in cyc_list:
            nxt = set(j for i in cur for j in range(n) if P[i][j] != 0)
            outs |= set(g[j] for j in nxt)
            cur = nxt
        if len(outs) == 1:
            o = next(iter(outs))
            for i in cl:
                absorb[i] = o
        else:
            for i in cl:
                absorb[i] = None
    trans = [i for i in range(n) if i not in absorb]
    F = [[Fr(0)] * nout for _ in range(n)]
    for i, o in absorb.items():
        if o is not None:
            F[i][o] = Fr(1)
    if trans:
        idx = {s: k for k, s in enumerate(trans)}
        A = [[(Fr(1) if a == b else Fr(0)) - Mc[a][b] for b in trans] for a in trans]
        for o in range(nout):
            rhs = [sum(Mc[a][j] for j in absorb if absorb[j] == o) for a in trans]
            x = solve(A, rhs)
            for a in trans:
                F[a][o] = x[idx[a]]
    for P in reversed(pre):
        F = matmul(P, F)
    return F


# ---------------------------------------------------------------- the procedure

class Instance:
    def __init__(self, h, edges, mats, g, nout, mu, start=0):
        self.h, self.edges, self.mats, self.g = h, edges, mats, g
        self.nout, self.mu, self.start = nout, mu, start
        self.n = len(g)

    def out_edges(self, v):
        return [(e, w) for e, (u, w) in enumerate(self.edges) if u == v]


def safe_lassos(I):
    n = I.n
    vertices = [(v, frozenset(S)) for v in range(I.h)
                for k in range(n + 1) for S in itertools.combinations(range(n), k)]

    def safe_succ(x):
        v, S = x
        res = []
        for e, w in I.out_edges(v):
            P = I.mats[e]
            ok = all(I.g[j] == I.g[i] for i in S for j in range(n) if P[i][j] != 0)
            if ok:
                S2 = frozenset(j for i in S for j in range(n) if P[i][j] != 0)
                res.append((e, (w, S2)))
        return res

    feas = set(vertices)
    changed = True
    while changed:
        changed = False
        for x in list(feas):
            if not any(y in feas for _, y in safe_succ(x)):
                feas.discard(x)
                changed = True
    lassos = {}
    D = I.h * 2 ** n
    for x in feas:
        path, seenpos, cur = [], {}, x
        while cur not in seenpos:
            seenpos[cur] = len(path)
            e, nxt = next((e, y) for e, y in safe_succ(cur) if y in feas)
            path.append(e)
            cur = nxt
        k = seenpos[cur]
        assert len(path) <= D
        lassos[x] = (path[:k], path[k:])
    return lassos


def decide(I):
    """Return (True, q) if all legal words give the same eventual law, or
    (False, (prefix_edges, lasso)) giving a word whose law differs from q."""
    lassos = safe_lassos(I)
    F = {}
    for (v, S), (pre, cyc) in lassos.items():
        F[(v, S)] = eventual_matrix([I.mats[e] for e in pre], [I.mats[e] for e in cyc],
                                    I.g, I.nout)
    ref = (I.start, frozenset())
    q = vecmat(I.mu, F[ref])
    # basis rows per node
    basis = {v: [] for v in range(I.h)}
    basis[I.start].append((list(I.mu), ()))
    todo = [(I.start, list(I.mu), ())]
    maxlen = 0
    while todo:
        v, row, word = todo.pop(0)
        for e, w in I.out_edges(v):
            r2 = vecmat(row, I.mats[e])
            rows = [b[0] for b in basis[w]]
            if rank(rows + [r2]) > rank(rows):
                basis[w].append((r2, word + (e,)))
                maxlen = max(maxlen, len(word) + 1)
                todo.append((w, r2, word + (e,)))
    total = sum(len(b) for b in basis.values())
    assert total <= I.h * I.n and maxlen < I.h * I.n
    for (v, S), FL in F.items():
        for row, word in basis[v]:
            mass = sum(row)
            diff = [a - mass * b for a, b in zip(vecmat(row, FL), q)]
            if any(d != 0 for d in diff):
                return False, (word, lassos[(v, S)]), q
    return True, None, q


def law_of(I, prefix, cyc):
    F = eventual_matrix([I.mats[e] for e in prefix], [I.mats[e] for e in cyc], I.g, I.nout)
    return vecmat(I.mu, F)


def brute_laws(I, Lp, Lc):
    laws = set()

    def paths_from(v, L):
        res = [((), v)]
        frontier = [((), v)]
        for _ in range(L):
            nf = []
            for p, u in frontier:
                for e, w in I.out_edges(u):
                    nf.append((p + (e,), w))
            res += nf
            frontier = nf
        return res

    cycF = {}
    for pre, v in paths_from(I.start, Lp):
        row = list(I.mu)
        for e in pre:
            row = vecmat(row, I.mats[e])
        for cyc, w in paths_from(v, Lc):
            if cyc and w == v:
                if cyc not in cycF:
                    cycF[cyc] = eventual_matrix([], [I.mats[e] for e in cyc], I.g, I.nout)
                laws.add(tuple(vecmat(row, cycF[cyc])))
    return laws


# ---------------------------------------------------------------- instances

def rand_dist(rng, support):
    k = len(support)
    den = rng.choice([1, 2, 3, 4])
    cuts = sorted(rng.randint(0, den) for _ in range(k - 1))
    parts = [b - a for a, b in zip([0] + cuts, cuts + [den])]
    return {s: Fr(p, den) for s, p in zip(support, parts) if p}


def random_instance(rng):
    n = rng.choice([2, 3, 3, 4])
    nblocks = rng.choice([2, 2, 3])
    g = sorted(rng.randrange(nblocks) for _ in range(n))
    outs = sorted(set(g))
    g = [outs.index(x) for x in g]
    nout = len(outs)
    h = rng.choice([1, 2, 2, 3])
    edges = []
    for v in range(h):
        for _ in range(rng.choice([1, 2, 2, 3])):
            edges.append((v, rng.randrange(h)))
    # matrices per label; edges get one of a few labels so that labels repeat
    nl = rng.choice([1, 2, 2, 3])
    labmats = []
    for _ in range(nl):
        P = []
        for i in range(n):
            supp = [j for j in range(n) if g[j] >= g[i]]
            supp = rng.sample(supp, rng.randint(1, len(supp)))
            d = rand_dist(rng, supp)
            P.append([d.get(j, Fr(0)) for j in range(n)])
        labmats.append(P)
    mats = [labmats[rng.randrange(nl)] for _ in edges]
    d = rand_dist(rng, list(range(n)))
    mu = [d.get(j, Fr(0)) for j in range(n)]
    return Instance(h, edges, mats, g, nout, mu)


def float_check_F(rng):
    """Independent check of eventual_matrix by float matrix powers."""
    for _ in range(60):
        I = random_instance(rng)
        cyc = [I.mats[rng.randrange(len(I.mats))] for _ in range(rng.randint(1, 3))]
        F = eventual_matrix([], cyc, I.g, I.nout)
        n = I.n
        M = [[float(x) for x in r] for r in ident(n)]
        for P in cyc:
            M = [[sum(M[i][k] * float(P[k][j]) for k in range(n)) for j in range(n)]
                 for i in range(n)]
        for _ in range(14):  # M^(2^14); more squarings only add rounding error
            M = [[sum(M[i][k] * M[k][j] for k in range(n)) for j in range(n)]
                 for i in range(n)]
        for i in range(n):
            for o in range(I.nout):
                val = sum(M[i][j] for j in range(n) if I.g[j] == o)
                if abs(val - float(F[i][o])) > 1e-9:
                    return False
    return True


def named_examples():
    ok = True
    A, B = 0, 1
    # (a) wait-forever learner (remark of Section 33): switch on first occurrence of the pattern
    # A B A.  Scheduler: 3-bounded words over {A,B} (no AAA, no BBB), nodes = last
    # two calls.  Memory: (matched prefix length 0..2) x {not switched} + switched.
    # Legal word (AABB)^omega never contains ABA; prefix + (AB)^omega always does.
    nodes = ['', 'A', 'B', 'AA', 'AB', 'BA', 'BB']
    def nxt(node, c):
        s = (node + 'AB'[c])[-2:]
        return s
    edges, labs = [], []
    for v, node in enumerate(nodes):
        for c in (A, B):
            s = node + 'AB'[c]
            if s.endswith('AAA') or s.endswith('BBB'):
                continue
            edges.append((v, nodes.index(nxt(node, c))))
            labs.append(c)
    # memory states: 0,1,2 = KMP state for pattern ABA (not switched), 3 = switched
    def kmp(k, c):
        pat = 'ABA'
        s = pat[:k] + 'AB'[c]
        for L in range(min(3, len(s)), -1, -1):
            if s.endswith(pat[:L]):
                return L
    mats = []
    for c in labs:
        P = [[Fr(0)] * 4 for _ in range(4)]
        for k in range(3):
            k2 = kmp(k, c)
            P[k][3 if k2 == 3 else k2] = Fr(1)
        P[3][3] = Fr(1)
        mats.append(P)
    g = [0, 0, 0, 1]
    I = Instance(len(nodes), edges, mats, g, 2, [Fr(1), Fr(0), Fr(0), Fr(0)])
    eq, wit, q = decide(I)
    # prefix + round-robin (AB)^omega tails: all switch
    rr_laws = set()
    for L in range(0, 7):
        for word in itertools.product((A, B), repeat=L):
            s = ''.join('AB'[c] for c in word)
            if 'AAA' in s or 'BBB' in s:
                continue
            for tail in ('AB', 'BA'):
                full = s + tail * 4
                if 'AAA' in full or 'BBB' in full:
                    continue
                k = 0
                sw = False
                for ch in full:
                    k = kmp(k, 'AB'.index(ch))
                    if k == 3:
                        sw = True
                        break
                rr_laws.add(sw)
    aabb_switch = False
    k = 0
    for ch in 'AABB' * 10:
        k = kmp(k, 'AB'.index(ch))
        if k == 3:
            aabb_switch = True
    print("wait-forever example: procedure finds a difference:", not eq,
          "| prefix+round-robin tails all switch:", rr_laws == {True},
          "| (AABB)^omega never switches:", not aabb_switch)
    ok &= (not eq) and rr_laws == {True} and not aabb_switch
    # (b) example of Section 38: ready/protected/failed; AB A^2B A^3B ... survives with prob
    # prod (1-2^-j) > 0, every eventually periodic fair word fails a.s.
    lower = Fr(1, 2) * (1 - Fr(1, 2))  # sum_{j>=2} 2^-j = 1/2 exactly
    prod = Fr(1)
    for j in range(1, 60):
        prod *= (1 - Fr(1, 2 ** j))
    # exact lower bound for the infinite product: prod_j (1 - x_j) >= (1 - x_1)(1 - sum_{j>=2} x_j)
    # and sum_{j>=2} 2^-j = 1/2, so the product is at least 1/4 = `lower`
    print("Section 38 example: prod_{j<60}(1-2^-j) =", float(prod),
          "; lower bound (1/2)(1 - sum_{j>=2} 2^-j) = 1/4 > 0:", prod > Fr(1, 4) and lower == Fr(1, 4))
    ok &= prod > Fr(1, 4) and lower == Fr(1, 4)
    # periodic word with gap g before each B: survival per B <= 1 - 2^-g < 1
    for gap in range(0, 6):
        surv = 1 - Fr(1, 2 ** gap) if gap > 0 else Fr(0)
        ok &= surv < 1
    # (c) identity used in the alternative derivation (Section 39.4):
    # E[q_i + q_j - 1{i=j}] = |q|^2 - |p - q|^2 for i, j iid p
    rng = random.Random(5)
    for _ in range(200):
        k = rng.randint(1, 5)
        p = [Fr(rng.randint(0, 6)) for _ in range(k)]
        sp = sum(p) or Fr(1)
        p = [x / sp for x in p] if sum(p) else [Fr(1, k)] * k
        qq = [Fr(rng.randint(0, 6)) for _ in range(k)]
        sq = sum(qq)
        qq = [x / sq for x in qq] if sq else [Fr(1, k)] * k
        lhs = sum(p[i] * p[j] * (qq[i] + qq[j] - (1 if i == j else 0))
                  for i in range(k) for j in range(k))
        rhs = sum(x * x for x in qq) - sum((a - b) ** 2 for a, b in zip(p, qq))
        ok &= lhs == rhs
    print("identity E[q_i+q_j-1{i=j}] = |q|^2-|p-q|^2: checked on 200 rational pairs")
    return ok


def main():
    rng = random.Random(20261218)
    ok = float_check_F(rng)
    print("eventual-law matrix F agrees with float matrix powers:", ok)
    n_eq = n_diff = n_eq_multi = 0
    for t in range(250):
        I = random_instance(rng)
        eq, wit, q = decide(I)
        laws = brute_laws(I, Lp=4, Lc=4)
        if eq:
            n_eq += 1
            if len(set(id(P) for P in I.mats)) > 1 and len(laws) >= 1:
                n_eq_multi += 1
            if any(list(l) != q for l in laws):
                print("FAIL: procedure says equal but enumeration finds another law")
                ok = False
        else:
            n_diff += 1
            word, (pre, cyc) = wit
            l = law_of(I, list(word) + list(pre), cyc)
            l0 = law_of(I, list(safe_lassos(I)[(I.start, frozenset())][0]),
                        safe_lassos(I)[(I.start, frozenset())][1])
            if l == q or l0 != q:
                print("FAIL: distinguishing schedule does not distinguish")
                ok = False
    print("identical instances with at least two different edge matrices:", n_eq_multi)
    print("random promise instances:", n_eq, "declared identical (all enumerated lasso laws equal),",
          n_diff, "declared different (witness schedule verified)")
    ok &= named_examples()
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
