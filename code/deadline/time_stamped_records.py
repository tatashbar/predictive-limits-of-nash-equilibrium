"""Theorem 18 on actual time-stamped records (small instances), Sections 20 to 22.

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
equality with the claimed value still verifies the lower bound; the upper bounds of the
theorem is a policy that works for all schedules.

Checks:
  1. Theorem 18 without projects, for (m, B) in (1,3), (1,4), (1,5), (2,5), (2,6), (2,7),
     (3,7), (3,8) and every t in [0, B]: the least worst number of terminal profiles is
     M_k of formula (2) for every budget k <= 2m + 1, for adaptive and for fixed purchases
     (the extra unit lets the observer also buy the history of c);
  2. Theorem 18 with projects (restricted adversary) on a path with two and three sites.
Theorem 19 on the same records: coverage_records.py.
Standard library only.

Run from the repository root:  python3 -I -B code/deadline/time_stamped_records.py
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
    # ---- 1. Theorem 18: counts, no projects (exact adversary) ----
    cases = [(1, 3), (1, 4), (1, 5), (2, 5), (2, 6), (2, 7), (3, 7), (3, 8)]
    for (m, B) in cases:
        for t in range(0, B + 1):
            players, rows = build_rows(m, [], B, t)
            r = min(m, (B - t) // 2)
            kmax = 2 * m + 1  # one unit more than 2m: lets the observer also buy c
            ad = solve(players, rows, kmax, lambda W: len(W))
            fx = fixed_values(players, rows, kmax, lambda W: len(W))
            fm = [formula2(m, r, min(k, 2 * m)) for k in range(kmax + 1)]
            good = (ad == fm == fx)
            ok &= good
            print("Thm18 m=%d B=%d t=%d r=%d rows=%d adaptive=%s fixed=%s formula=%s %s" % (
                m, B, t, r, len(rows), ad, fx, fm, "ok" if good else "MISMATCH"))
    # ---- 2. Theorem 18 with projects present (restricted adversary) ----
    for (m, edges, B) in [(2, [(0, 1)], 6), (3, [(0, 1), (1, 2)], 9)]:
        for t in range(0, B + 1):
            players, rows = build_rows(m, edges, B, t)
            r = min(m, (B - t) // 2)
            kmax = 2 * m
            ad = solve(players, rows, kmax, lambda W: len(W))
            fm = [formula2(m, r, k) for k in range(kmax + 1)]
            good = (ad == fm)
            ok &= good
            print("Thm18+projects m=%d E=%s B=%d t=%d r=%d adaptive=%s formula=%s %s" % (
                m, edges, B, t, r, ad, fm, "ok" if good else "MISMATCH"))
    print("RESULT: PASS" if ok else "RESULT: FAIL")
