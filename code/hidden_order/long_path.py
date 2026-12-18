"""Theorem 16 (shortest witnesses), Section 19: exact shortest improving paths in the core gadget.

The core gadget of the proof in the unit-edge cutoff form, for (r, m) = (1, 1), (2, 1),
(3, 1), (1, 2) and (2, 2): the shortest strict-move path from the start to the target,
found by breadth-first search over all profiles, has length r(2m + 1) + 13m; the target is
a sink; the core is bipartite with X, L, C, Y+ and Y- on one side; no edge is repeated.
The odd-degree conversion adds reservoirs that never change action, so it does not change
these distances (argued in the text, not built here).
Exact (integer) arithmetic. Standard library only.

Run from the repository root:  python3 -I -B code/hidden_order/long_path.py
"""
from collections import deque

ok = True


def build(r, m):
    V = []
    def add(v):
        V.append(v)
    for j in range(r):
        add(("X", j))
    for i in range(1, m + 1):
        for nm in ("K", "M", "Yp", "Zp", "Ym", "Zm", "L", "C"):
            add((nm, i))
        for t in (1, 2):
            add(("P", i, t)); add(("Q", i, t))
    E = []
    for j in range(r):
        for i in range(1, m + 1):
            E += [(("X", j), ("K", i)), (("X", j), ("M", i))]
            for t in (1, 2):
                E += [(("X", j), ("P", i, t)), (("X", j), ("Q", i, t))]
    for i in range(1, m + 1):
        E.append((("K", i), ("L", i)))
        if i > 1:
            E.append((("K", i), ("C", i - 1)))
        E.append((("K", i), ("Yp", i)))
        E.append((("Yp", i), ("Zp", i)))
        E += [(("M", i), ("L", i)), (("M", i), ("C", i)), (("M", i), ("Ym", i))]
        E.append((("Ym", i), ("Zm", i)))
    idx = {v: k for k, v in enumerate(V)}
    adj = [[] for _ in V]
    for a, b in E:
        adj[idx[a]].append(idx[b]); adj[idx[b]].append(idx[a])
    cut = [0] * len(V)
    for v in V:
        k = idx[v]
        nm = v[0]
        if nm == "X":
            cut[k] = 3 * m
        elif nm == "K":
            cut[k] = r + 1 if v[1] == 1 else r + 2
        elif nm == "M":
            cut[k] = 2
        elif nm in ("Yp", "Zp", "Zm"):
            cut[k] = 1
        elif nm == "Ym":
            cut[k] = 2
        elif nm in ("P", "L"):
            cut[k] = len(adj[k]) + 1  # forced down
        elif nm in ("Q", "C"):
            cut[k] = 0  # forced up
    start_hi = {"P", "L", "M", "Ym", "Zm"}
    start = 0
    for v in V:
        if v[0] in start_hi:
            start |= 1 << idx[v]
    tgt_hi = {"K", "M", "X", "Yp", "Zp", "Q", "C"}
    target = 0
    for v in V:
        if v[0] in tgt_hi:
            target |= 1 << idx[v]
    return V, E, adj, cut, start, target


def resp(k, st, adj, cut):
    ones = sum(1 for n in adj[k] if st >> n & 1)
    return 1 if ones >= cut[k] else 0


def bfs(V, adj, cut, start, target):
    n = len(V)
    seen = bytearray(1 << n)
    seen[start] = 1
    frontier = [start]
    dist = 0
    while frontier:
        if target in frontier:
            return dist
        nxt = []
        for st in frontier:
            for k in range(n):
                b = st >> k & 1
                if resp(k, st, adj, cut) != b:
                    y = st ^ (1 << k)
                    if not seen[y]:
                        seen[y] = 1
                        nxt.append(y)
        frontier = nxt
        dist += 1
    return None


cases = [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2)]
for (r, m) in cases:
    V, E, adj, cut, start, target = build(r, m)
    is_sink = all(resp(k, target, adj, cut) == (target >> k & 1) for k in range(len(V)))
    simple = len({frozenset(e) for e in E}) == len(E)
    side = {}
    for v in V:
        side[v] = 0 if v[0] in ("X", "L", "C", "Yp", "Ym") else 1
    bip = all(side[a] != side[b] for a, b in E)
    d = bfs(V, adj, cut, start, target)
    claim = r * (2 * m + 1) + 13 * m
    good = is_sink and simple and bip and d == claim
    ok &= good
    print("r=%d m=%d: %d core vertices, BFS distance %s, claimed r(2m+1)+13m = %d, target sink=%s bipartite=%s %s" % (
        r, m, len(V), d, claim, is_sink, bip, "ok" if good else "FAIL"))
print("RESULT: PASS" if ok else "RESULT: FAIL")
