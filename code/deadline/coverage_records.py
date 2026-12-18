"""Theorem 19 on actual time-stamped records (small instances), Sections 20 to 23.

Model of Sections 4 and 20: m pairs (a_i, b_i), the common player c, one project player
f_e per edge of a simple graph H (no lists). Start: b_i = x_i for an arbitrary x in
{0,1}^m, c = 1, every other player 0. A B-bounded schedule calls every player in its
first window [1..B]; tick 1 is a first call; conversely every injective assignment of
first-call ticks in [1..B] that uses tick 1 is realized by a B-bounded periodic word (fill
the other ticks with repeated calls). Pair dynamics: the first call at a pair creates
permanent agreement; a_i first gives the terminal bit x_i, b_i first gives 0. The player c
turns off at its first call. A project, when called, plays the AND of its two b players.
The observer buys complete action histories through time t, one player per unit,
adaptively; the record of a player is its action at every tick, without call identities.
Exact game-tree search over the finite set of distinct (record vector, terminal vector)
rows; integer arithmetic.

When H has edges the adversary is restricted to words in which c is called at tick 1 and
every other repeated call in [1..B] is a call to c (projects then move once in the first
window). The observer's guarantee against this smaller family can only be better, so
equality with the claimed value still verifies the lower bound; the upper bounds of
Theorem 19 are policies that work for all schedules.

Checks (positive Nash coverage, criterion of Section 23): the least adaptive and the
least fixed budget for r = 0, 1, 2 on the edge (m = 2, B = 6), the path with three sites
(B = 9) and one edge with an isolated site (m = 3, B = 8), at every t with r <= 2: tau(H)
for r = 0, formula (3) and nu(H) for r = 1, no budget for r = 2.
Theorem 18 on the same records: time_stamped_records.py.
Standard library only.

Run from the repository root:  python3 -I -B code/deadline/coverage_records.py
"""
import itertools
import sys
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


def build_rows(m, edges, B, t):
    players = [("a", i) for i in range(m)] + [("b", i) for i in range(m)] + [("c", 0)] + [("f", e) for e in range(len(edges))]
    P = len(players)
    assert B >= P
    restricted = len(edges) > 0
    rows = set()
    free = [p for p in range(P) if not (restricted and players[p][0] == "c")]
    cidx = players.index(("c", 0))
    ticks_avail = list(range(2, B + 1)) if restricted else list(range(1, B + 1))
    for x in itertools.product((0, 1), repeat=m):
        for assign in itertools.permutations(ticks_avail, len(free)):
            first = [None] * P
            for p, tk in zip(free, assign):
                first[p] = tk
            if restricted:
                first[cidx] = 1
            elif 1 not in assign:
                continue
            fa = first[:m]
            fb = first[m:2 * m]

            def bval(i, tau):
                if x[i] == 1 and fb[i] < fa[i] and fb[i] <= tau:
                    return 0
                return x[i]

            rec = []
            for i in range(m):
                sw = fa[i] if (x[i] == 1 and fa[i] < fb[i] and fa[i] <= t) else None
                rec.append(("a", sw))
            for i in range(m):
                sw = fb[i] if (x[i] == 1 and fb[i] < fa[i] and fb[i] <= t) else None
                rec.append(("b", x[i], sw))
            fc = first[cidx]
            rec.append(("c", fc if fc <= t else None))
            for e, (u, v) in enumerate(edges):
                F = first[2 * m + 1 + e]
                if F <= t:
                    val = bval(u, F - 1) & bval(v, F - 1)
                    rec.append(("f", F if val == 1 else None))
                else:
                    rec.append(("f", None))
            w = tuple(x[i] if fa[i] < fb[i] else 0 for i in range(m))
            rows.add((tuple(rec), w))
    rows = list(rows)
    return players, rows


def solve(players, rows, kmax, leaf_value, minimize=True):
    """Adaptive value for budgets 0..kmax.  leaf_value(set_of_w) -> number
    (count) to be minimized by the observer and maximized by nature."""
    P = len(players)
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


def fixed_values(players, rows, kmax, leaf_value):
    P = len(players)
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
    """Leaf value 1 if a single Nash report can cover the family of terminal vectors,
    2 otherwise (criterion of Section 23: no edge between two variable sites whose
    project varies); 2 rather than 1 so that the pruning 'here <= 1' does not stop."""
    def f(W):
        W = list(W)
        m = len(W[0])
        var = [len({w[i] for w in W}) > 1 for i in range(m)]
        for (u, v) in edges:
            if var[u] and var[v] and len({w[u] & w[v] for w in W}) > 1:
                return 2  # 'bad' encoded as 2 so that the pruning 'here<=1' does not stop
        return 1
    return f


if __name__ == "__main__":
    ok = True
    # ---- Theorem 19: least budgets for positive Nash coverage ----
    # claimed: r = 0: tau(H); r = 1: adaptive formula (3), fixed nu(H); r >= 2: none
    cases = [
        (2, [(0, 1)], 6, {0: 1, 1: 2, 2: None}),
        (3, [(0, 1), (1, 2)], 9, {0: 1, 1: 3, 2: None}),
        (3, [(0, 1)], 8, {0: 1, 1: 2, 2: None}),
    ]
    for (m, edges, B, claim) in cases:
        for t in range(0, B + 1):
            r = min(m, (B - t) // 2)
            if r > 2:
                continue
            players, rows = build_rows(m, edges, B, t)
            kmax = 2 * m + len(edges) + 1
            ad = solve(players, rows, kmax, coverage_bad(edges))
            least = next((k for k in range(kmax + 1) if ad[k] == 1), None)
            fx = fixed_values(players, rows, min(kmax, 2 * m), coverage_bad(edges))
            least_fixed = next((k for k in range(len(fx)) if fx[k] == 1), None)
            want = claim[min(r, 2)]
            nuH = len({v for e in edges for v in e})
            want_fixed = {0: claim[0], 1: nuH, 2: None}[min(r, 2)]
            good = (least == want) and (least_fixed == want_fixed)
            ok &= good
            print("Thm19 m=%d E=%s B=%d t=%d r=%d rows=%d least adaptive=%s (claim %s) least fixed=%s (claim %s) %s" % (
                m, edges, B, t, r, len(rows), least, want, least_fixed, want_fixed, "ok" if good else "MISMATCH"))
    print("RESULT: PASS" if ok else "RESULT: FAIL")
