"""Theorems 18 and 19 on the short instances, by direct simulation of the network on every covering word.

Unlike time_stamped_records.py, which works with the first-call times of a B-bounded
schedule, this program simulates the threshold network of Sections 4 and 20 itself:
pairs a_i, b_i joined with weight W = 3 (thresholds W/2 and (W + d_i)/2), one unanimity
project per edge (unit links to the b players, threshold 3/2), and the common player c,
kept isolated (threshold one above its incident weight, so it turns off at its first
call). Start: b_i = x_i, c = 1, every other player 0. A called player best responds and
stays on ties. Schedules: every word of length B that calls every player, repeated forever
(each window of B ticks then contains every player, so the schedule is B-bounded). The
record of a player through time t is its action at every tick 0, ..., t, without call
identities; the terminal profile is reached when a whole period passes without a change.
Instances (as (sites, projects, B)): (1, none, 3), (1, none, 4), (2, one edge, 6),
(2, one edge, 7); every covering word and every start, i.e. 12 + 72 + 2880 + 60480 =
63,444 scheduled paths.
Checks, by an exact game-tree search over the distinct (records, terminal profile) rows,
for every observation time t in [0, B] with r = min(m, floor((B - t)/2)):
  1. Theorem 18: for adaptive and for fixed purchases of complete histories (any player,
     one unit each, k <= 2m + 1) the least worst number of terminal profiles equals M_k
     of formula (2) (with k capped at 2m);
  2. Theorem 19 on the edge: the least adaptive and the least fixed budget for positive
     Nash coverage (criterion of Section 23) are tau(H) = 1 for r = 0, formula (3) = 2 and
     nu(H) = 2 for r = 1, and no budget suffices for r = 2;
  3. every simulated path settles at y(w) of Lemma 17 (w_i = x_i if the first call of a_i
     precedes the first call of b_i, 0 otherwise; projects at the AND of their sites).
Integer and rational arithmetic. Standard library only.

Run from the repository root:  python3 -I -B code/deadline/covering_words.py
"""
import itertools
import sys
from fractions import Fraction as F
from functools import lru_cache
from math import comb

sys.setrecursionlimit(100000)


def S(s, l):
    if l < 0:
        return 0
    return sum(comb(s, j) for j in range(0, min(s, l) + 1))


def formula2(m, r, k):
    best = None
    for p in range(0, m + 1):
        for s in range(0, m - p + 1):
            if 2 * p + s > k:
                continue
            val = max(2 ** (m - p - s + q) * S(s, r - q) for q in range(0, min(p, r) + 1))
            best = val if best is None else min(best, val)
    return best


def network(m, edges):
    W = 3
    players = [("a", i) for i in range(m)] + [("b", i) for i in range(m)] + [("c", 0)] + \
              [("f", k) for k in range(len(edges))]
    idx = {v: n for n, v in enumerate(players)}
    nbr = [[] for _ in players]
    th = [F(0)] * len(players)
    d = [sum(1 for e in edges if i in e) for i in range(m)]

    def link(u, v, w):
        nbr[idx[u]].append((idx[v], w))
        nbr[idx[v]].append((idx[u], w))
    for i in range(m):
        link(("a", i), ("b", i), W)
        th[idx[("a", i)]] = F(W, 2)
        th[idx[("b", i)]] = F(W + d[i], 2)
    for k, e in enumerate(edges):
        for i in e:
            link(("f", k), ("b", i), 1)
        th[idx[("f", k)]] = F(len(e)) - F(1, 2)
    th[idx[("c", 0)]] = F(1)
    return players, idx, nbr, th


def simulate(m, edges, word, x, t_max):
    players, idx, nbr, th = network(m, edges)
    st = [0] * len(players)
    for i in range(m):
        st[idx[("b", i)]] = x[i]
    st[idx[("c", 0)]] = 1
    hist = [tuple(st)]
    B = len(word)
    tick = 0
    quiet = 0
    while True:
        v = word[tick % B]
        D = sum(w * st[u] for u, w in nbr[v]) - th[v]
        new = 1 if D > 0 else (0 if D < 0 else st[v])
        changed = new != st[v]
        st[v] = new
        tick += 1
        if tick <= t_max:
            hist.append(tuple(st))
        quiet = 0 if changed else quiet + 1
        if tick >= t_max and quiet >= B:
            break
    return players, hist, tuple(st)


def solve(P, rows, kmax, leaf_value):
    recs = [r[0] for r in rows]
    ws = [r[1] for r in rows]

    @lru_cache(maxsize=None)
    def V(idx, k):
        here = leaf_value(frozenset(ws[i] for i in idx))
        if k == 0 or here <= 1:
            return here
        best = here
        for p in range(P):
            groups = {}
            for i in idx:
                groups.setdefault(recs[i][p], []).append(i)
            if len(groups) == 1:
                continue
            worst = 0
            for g in groups.values():
                v = V(tuple(g), k - 1)
                if v > worst:
                    worst = v
                    if worst >= best:
                        break
            if worst < best:
                best = worst
        return best

    allidx = tuple(range(len(rows)))
    return [V(allidx, k) for k in range(kmax + 1)]


def fixed_values(P, rows, kmax, leaf_value):
    out = []
    for k in range(kmax + 1):
        best = None
        for Q in itertools.combinations(range(P), min(k, P)):
            groups = {}
            for rec, w in rows:
                groups.setdefault(tuple(rec[p] for p in Q), set()).add(w)
            worst = max(leaf_value(frozenset(g)) for g in groups.values())
            best = worst if best is None else min(best, worst)
        out.append(best)
    return out


def coverage_bad(edges):
    """Leaf value 1 if a single Nash report can cover the family of terminal vectors
    (criterion of Section 23), 2 otherwise."""
    def f(Wset):
        Wl = list(Wset)
        m = len(Wl[0])
        var = [len({w[i] for w in Wl}) > 1 for i in range(m)]
        for (u, v) in edges:
            if var[u] and var[v] and len({w[u] & w[v] for w in Wl}) > 1:
                return 2
        return 1
    return f


ok = True
total_paths = 0
for (m, edges, B) in [(1, [], 3), (1, [], 4), (2, [(0, 1)], 6), (2, [(0, 1)], 7)]:
    players, idx, nbr, th = network(m, edges)
    N = len(players)
    words = [w for w in itertools.product(range(N), repeat=B) if len(set(w)) == N]
    runs = []
    good_limit = True
    for w in words:
        for x in itertools.product((0, 1), repeat=m):
            _, hist, fin = simulate(m, edges, w, x, B)
            fa = [w.index(idx[("a", i)]) for i in range(m)]
            fb = [w.index(idx[("b", i)]) for i in range(m)]
            yw = tuple(x[i] if fa[i] < fb[i] else 0 for i in range(m))
            expect = [0] * N
            for i in range(m):
                expect[idx[("a", i)]] = expect[idx[("b", i)]] = yw[i]
            for k, e in enumerate(edges):
                expect[idx[("f", k)]] = int(all(yw[i] for i in e))
            good_limit &= list(fin) == expect
            runs.append((hist, yw))
    total_paths += len(runs)
    ok &= good_limit
    print(f"m={m} edges={edges} B={B}: {N} players, {len(words)} covering words, {len(runs)} scheduled paths;"
          f" every path settles at y(w) of Lemma 17: {good_limit}")
    for t in range(0, B + 1):
        r = min(m, (B - t) // 2)
        rows = list({(tuple(tuple(hist[tau][p] for tau in range(t + 1)) for p in range(N)), yw)
                     for hist, yw in runs})
        kmax = 2 * m + 1
        ad = solve(N, rows, kmax, lambda Ws: len(Ws))
        fx = fixed_values(N, rows, kmax, lambda Ws: len(Ws))
        fm = [formula2(m, r, min(k, 2 * m)) for k in range(kmax + 1)]
        good = ad == fm == fx
        line = f"  t={t} r={r} rows={len(rows)} Theorem 18: adaptive={ad} fixed={fx} formula (2)={fm} {'ok' if good else 'MISMATCH'}"
        if edges:
            cov = solve(N, rows, kmax, coverage_bad(edges))
            least = next((k for k in range(kmax + 1) if cov[k] == 1), None)
            fcov = fixed_values(N, rows, kmax, coverage_bad(edges))
            least_fixed = next((k for k in range(kmax + 1) if fcov[k] == 1), None)
            want = {0: 1, 1: 2, 2: None}[min(r, 2)]
            good19 = least == want and least_fixed == want
            good &= good19
            line += f"; Theorem 19: least adaptive={least} least fixed={least_fixed} (claim {want}) {'ok' if good19 else 'MISMATCH'}"
        ok &= good
        print(line)
print(f"total scheduled paths: {total_paths}")
print("RESULT: PASS" if ok else "RESULT: FAIL")
