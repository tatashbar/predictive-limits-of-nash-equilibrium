"""Theorem 14 (reachability under a hidden order), Section 17: the clock-and-label reduction.

Part 1 (cutoff form). For five small formulas (one unsatisfiable) the gadget of the proof
is built (inputs z, zbar per variable; four clocks; for each positive label a vertex K
with five leaves of its own; for each negative label a vertex M with six leaves of its
own) and ALL strict-move paths (every fair schedule) are explored on an exact quotient in
which the identical leaves of a label and the four identical clocks are represented by
counts. Checks: the success sets of the reachable sinks are exactly the jointly
satisfiable label subsets, and each sink is determined by its success set; the one-sweep
order of the proof realizes every jointly satisfiable subset and is a fixed point of the
next sweep; the all-success profile is a sink even for the unsatisfiable formula and is
reachable iff the formula is satisfiable.
Part 2 (odd-majority conversion). For every degree d <= 15 and cutoff k in [0, d + 1],
|d - 2k + 1| fixed neighbours (bit 1 if d - 2k + 1 > 0, else 0), each with two leaves of
its own, make strict majority over an odd degree equal to the cutoff rule, and the fixed
neighbours are frozen; the whole converted graph of one formula is simple, bipartite (by
2-colouring) and has only odd degrees.
Exact (integer) arithmetic. Standard library only.

Run from the repository root:  python3 -I -B code/hidden_order/sat_reduction.py
"""
import itertools
from collections import deque

ok = True


def labels_of(nvars, clauses, extra_neg_copies=()):
    """inputs: 2*v -> z_v, 2*v+1 -> zbar_v.  A label is (sign, frozenset(inputs))."""
    labs = []
    for v in range(nvars):
        labs.append(("+", frozenset({2 * v, 2 * v + 1})))
        labs.append(("-", frozenset({2 * v, 2 * v + 1})))
    for v in extra_neg_copies:
        labs.append(("-", frozenset({2 * v, 2 * v + 1})))
    for cl in clauses:
        inputs = frozenset(2 * (abs(l) - 1) + (0 if l > 0 else 1) for l in cl)
        labs.append(("+", inputs))
    return labs


def jointly_satisfiable(labs, S, nin):
    for u in itertools.product((0, 1), repeat=nin):
        if all((any(u[i] for i in labs[j][1]) if labs[j][0] == "+" else any(not u[i] for i in labs[j][1])) for j in S):
            return True
    return False


def explore(labs, nin):
    L = len(labs)
    nleaf = [5 if s == "+" else 6 for s, _ in labs]
    cut = [5 if s == "+" else 6 + len(I) for s, I in labs]
    start = (0, 4) + tuple((0, 0) if s == "+" else (1, 6) for s, _ in labs)

    def moves(st):
        inp, clk = st[0], st[1]
        lab = st[2:]
        out = []
        for i in range(nin):
            if not inp >> i & 1:
                out.append((inp | 1 << i, clk) + lab)
        if clk > 0:
            out.append((inp, clk - 1) + lab)
        for j in range(L):
            bit, lv = lab[j]
            ones = clk + sum(1 for i in labs[j][1] if inp >> i & 1) + lv
            resp = 1 if ones >= cut[j] else 0
            if resp != bit:
                nl = list(lab); nl[j] = (resp, lv)
                out.append((inp, clk) + tuple(nl))
            if bit == 1 and lv < nleaf[j]:
                nl = list(lab); nl[j] = (bit, lv + 1)
                out.append((inp, clk) + tuple(nl))
            if bit == 0 and lv > 0:
                nl = list(lab); nl[j] = (bit, lv - 1)
                out.append((inp, clk) + tuple(nl))
        return out

    seen = {start}
    dq = deque([start])
    sinks = []
    while dq:
        st = dq.popleft()
        mv = moves(st)
        if not mv:
            sinks.append(st)
        for nx in mv:
            if nx not in seen:
                seen.add(nx)
                dq.append(nx)
    return start, seen, sinks, moves, cut, nleaf


def success_set(labs, st):
    return frozenset(j for j in range(len(labs)) if (st[2 + j][0] == 1) == (labs[j][0] == "+"))


def sweep(labs, nin, st, order, cut, nleaf):
    """order: list of ('in', i) / ('clk',) / ('lab', j) / ('leaf', j) calls."""
    inp, clk = st[0], st[1]
    lab = [list(x) for x in st[2:]]
    for call in order:
        if call[0] == "in":
            inp |= 1 << call[1]
        elif call[0] == "clk":
            clk = max(clk - 1, 0)
        elif call[0] == "lab":
            j = call[1]
            ones = clk + sum(1 for i in labs[j][1] if inp >> i & 1) + lab[j][1]
            lab[j][0] = 1 if ones >= cut[j] else 0
        else:
            j = call[1]
            if lab[j][0] == 1 and lab[j][1] < nleaf[j]:
                lab[j][1] += 1
            elif lab[j][0] == 0 and lab[j][1] > 0:
                lab[j][1] -= 1
    return (inp, clk) + tuple(tuple(x) for x in lab)


def proof_order(labs, nin, S, u, nleaf):
    order = [("in", i) for i in range(nin) if u[i]]
    for j in S:
        if labs[j][0] == "+":
            order += [("lab", j)] + [("leaf", j)] * nleaf[j]
    order += [("clk",)] * 4
    for j in S:
        if labs[j][0] == "-":
            order += [("lab", j)] + [("leaf", j)] * nleaf[j]
    order += [("in", i) for i in range(nin) if not u[i]]
    for j in range(len(labs)):
        if j not in S:
            order += [("lab", j)] + [("leaf", j)] * nleaf[j]
    return order


formulas = [
    ("1 var, no clause", 1, []),
    ("(z)", 1, [[1]]),
    ("(z)&(~z) unsat", 1, [[1], [-1]]),
    ("2 vars, no clause", 2, []),
    ("(z1 v ~z2)", 2, [[1, -2]]),
]
for name, nv, cls in formulas:
    labs = labels_of(nv, cls)
    nin = 2 * nv
    start, seen, sinks, moves, cut, nleaf = explore(labs, nin)
    succ = {success_set(labs, st) for st in sinks}
    jsat = {frozenset(S) for k in range(len(labs) + 1) for S in itertools.combinations(range(len(labs)), k)
            if jointly_satisfiable(labs, S, nin)}
    good = (succ == jsat) and len(succ) == len(sinks)
    good &= all(st[0] == (1 << nin) - 1 and st[1] == 0 and all(lv == (nleaf[j] if b else 0) for j, (b, lv) in enumerate(st[2:])) for st in sinks)
    # one-sweep realization
    for S in jsat:
        u = next(u for u in itertools.product((0, 1), repeat=nin)
                 if all((any(u[i] for i in labs[j][1]) if labs[j][0] == "+" else any(not u[i] for i in labs[j][1])) for j in S))
        order = proof_order(labs, nin, sorted(S), u, nleaf)
        end = sweep(labs, nin, start, order, cut, nleaf)
        good &= (end in sinks) and success_set(labs, end) == S
        good &= sweep(labs, nin, end, order, cut, nleaf) == end
    # all-success profile is a sink; reachable iff satisfiable
    allsucc = (2 ** nin - 1, 0) + tuple((1, 5) if s == "+" else (0, 0) for s, _ in labs)
    good &= (moves(allsucc) == [])
    sat = any(all(any((u[abs(l) - 1] == 1) == (l > 0) for l in cl) for cl in cls) for u in itertools.product((0, 1), repeat=nv))
    good &= ((allsucc in seen) == sat)
    ok &= good
    print("%-18s labels=%d reachable states=%d sinks=%d jointly satisfiable subsets=%d satisfiable=%s %s" % (
        name, len(labs), len(seen), len(sinks), len(jsat), sat, "ok" if good else "FAIL"))

# ---------------- Part 2 ----------------
def majority(ones, deg):
    return 1 if 2 * ones > deg else 0


for d in range(0, 16):
    for k in range(0, d + 2):
        f = abs(d - 2 * k + 1)
        bit = 1 if d - 2 * k + 1 > 0 else 0
        deg = d + f
        if deg % 2 != 1:
            ok = False
            print("even degree", d, k)
        for ones in range(0, d + 1):
            if majority(ones + f * bit, deg) != (1 if ones >= k else 0):
                ok = False
                print("conversion fails", d, k, ones)
# added neighbour with two leaves of its own: degree 3, frozen at its bit whatever the core vertex does
for bit in (0, 1):
    for core in (0, 1):
        if majority(2 * bit + core, 3) != bit or majority(bit, 1) != bit:
            ok = False
print("Part 2a: cutoff -> odd strict majority equivalence for d <= 15, all k in [0, d+1]", "ok" if ok else "FAIL")

# full converted graph for one formula: bipartite, odd degrees
labs = labels_of(2, [[1, -2]])
nin = 4
V = []
E = []
cut = {}
def add(name, c=None):
    V.append(name)
    if c is not None:
        cut[name] = c
for i in range(nin):
    add(("in", i))
for c in range(4):
    add(("clk", c))
for j, (s, I) in enumerate(labs):
    add(("lab", j))
    for l in range(5 if s == "+" else 6):
        add(("leaf", j, l))
        E.append((("lab", j), ("leaf", j, l)))
    for c in range(4):
        E.append((("lab", j), ("clk", c)))
    for i in I:
        E.append((("lab", j), ("in", i)))
deg = {v: 0 for v in V}
for a, b in E:
    deg[a] += 1; deg[b] += 1
for j, (s, I) in enumerate(labs):
    cut[("lab", j)] = 5 if s == "+" else 6 + len(I)
    for l in range(5 if s == "+" else 6):
        cut[("leaf", j, l)] = 1
for i in range(nin):
    cut[("in", i)] = 0
for c in range(4):
    cut[("clk", c)] = deg[("clk", c)] + 1
core = list(V)
for v in core:
    d, k = deg[v], cut[v]
    f = abs(d - 2 * k + 1)
    for a in range(f):
        F = ("fix", v, a)
        V += [F, ("fixleaf", v, a, 0), ("fixleaf", v, a, 1)]
        E += [(v, F), (F, ("fixleaf", v, a, 0)), (F, ("fixleaf", v, a, 1))]
adj = {v: [] for v in V}
for a, b in E:
    adj[a].append(b); adj[b].append(a)
col = {}
bip = True
for s0 in V:
    if s0 in col:
        continue
    col[s0] = 0
    dq = deque([s0])
    while dq:
        x = dq.popleft()
        for y in adj[x]:
            if y not in col:
                col[y] = 1 - col[x]; dq.append(y)
            elif col[y] == col[x]:
                bip = False
odd = all(len(adj[v]) % 2 == 1 for v in V)
simple = len(set(frozenset(e) for e in E)) == len(E)
ok &= bip and odd and simple
print("Part 2b: converted graph (2 variables, 1 clause): %d vertices, %d edges, bipartite=%s, all degrees odd=%s, simple=%s" % (
    len(V), len(E), bip, odd, simple))
print("RESULT: PASS" if ok else "RESULT: FAIL")
