"""The network construction of Section 4, Lemma 3 (Section 5) and Proposition 1 (Section 2).

Builds the network of Section 4 (pairs a_i, b_i with weight W, unanimity projects f_e,
one observation chain per list with AND sources, copy players and an output, the common
player c) with the weights and thresholds of the text, and runs the schedule of Section 4.
Checks, in exact rational arithmetic (fractions):
  1. Lemma 3: for every start x the limit is y(x) (a_i = b_i = x_i, f_e = AND of the sites
     of e, every other action 0) and is a strict equilibrium; the record of every player
     through round h <= T reveals nothing, one bit, or exactly the first min(|S|, (h-1)_+)
     bits of one list S, and the projects have not moved; on two small instances a full
     enumeration of pure profiles gives exactly 2^m pure equilibria, all of the form y(x).
     Instances: the path 12, 23, 34 with lists 12, 34, 13, three further instances and four
     random instances (fixed seed);
  2. the concrete partial history of Section 5: the last output reads 0, 0, 1, 1 for
     x = 1010 and x = 1110, the project triples are 000 and 110, and four strict limits fit
     that record;
  3. Proposition 1 on 300 random weighted threshold networks with 2 to 5 players (fixed
     seed): every change raises the potential by |D_i|, there are at most 2^n - 1 changes
     and an equilibrium after P 2^n updates, the terminal map is isotone, and a box cell is
     identified iff its least and greatest starts have the same limit.
Standard library only.

Run from the repository root:  python3 -I -B code/known_order/network_and_records.py
"""
from fractions import Fraction as F
from itertools import product, combinations
import random

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


class Net:
    def __init__(self):
        self.th = {}
        self.adj = {}

    def add(self, v, th):
        self.th[v] = F(th)
        self.adj.setdefault(v, {})

    def link(self, u, v, w):
        w = F(w)
        self.adj[u][v] = self.adj[u].get(v, 0) + w
        self.adj[v][u] = self.adj[v].get(u, 0) + w

    def D(self, v, x):  # x: dict of actions (0/1 or probabilities)
        return sum(w * x[u] for u, w in self.adj[v].items()) - self.th[v]

    def br(self, v, x):
        d = self.D(v, x)
        return 1 if d > 0 else (0 if d < 0 else x[v])


def build(m, edges, lists):
    """Section 4 construction. sites 1..m; edges: list of tuples; lists: list of tuples."""
    N = Net()
    d = {i: sum(1 for e in edges if i in e) for i in range(1, m + 1)}
    # observation chains
    chains = []  # (list index, position j, [AND, copy1, ..., copy_{j-1}], weights)
    Dout = {i: F(0) for i in range(1, m + 1)}
    for s, S in enumerate(lists):
        N.add(('out', s), F(1, 2))
        for j in range(1, len(S) + 1):
            # elements from AND (dist 0) to copy j-1 (dist j-1); last element feeds output with weight 1
            names = [('and', s, j)] + [('cp', s, j, k) for k in range(1, j)]
            # downstream weights backwards
            v = F(1)
            down = {}
            inw = {}
            for nm in reversed(names):
                down[nm] = v
                inw[nm] = 2 * v + 1
                v = inw[nm]
            for nm in names:
                if nm[0] == 'and':
                    N.add(nm, 3 * inw[nm] / 2)
                else:
                    N.add(nm, inw[nm] / 2)
            chains.append((s, j, names, inw))
            Dout[S[j - 1]] += inw[names[0]]
    W = 1
    while not (W > 2 * max(d[i] + Dout[i] for i in d) and W >= 2 * max(d.values()) + 1):
        W += 1
    for i in range(1, m + 1):
        N.add(('a', i), F(W, 2))
        N.add(('b', i), F(W + d[i], 2))
        N.link(('a', i), ('b', i), W)
    for e in edges:
        N.add(('f', e), F(len(e)) - F(1, 2))
        for i in e:
            N.link(('f', e), ('b', i), 1)
    N.add('c', 0)
    for (s, j, names, inw) in chains:
        S = lists[s]
        andn = names[0]
        N.link(andn, ('b', S[j - 1]), inw[andn])
        N.link(andn, 'c', inw[andn])
        for k in range(1, len(names)):
            N.link(names[k - 1], names[k], inw[names[k]])
        N.link(names[-1], ('out', s), 1)
    N.th['c'] = sum(N.adj['c'].values()) + 1
    T = 1 + max([len(S) for S in lists], default=0)
    # round order: outputs, copies in decreasing distance from AND, AND sources, c, all a, all b
    outs = [('out', s) for s in range(len(lists))]
    copies = []
    for (s, j, names, inw) in chains:
        for k in range(1, len(names)):
            copies.append((k, names[k]))
    copies = [nm for k, nm in sorted(copies, key=lambda t: -t[0])]
    ands = [names[0] for (s, j, names, inw) in chains]
    rnd = outs + copies + ands + ['c'] + [('a', i) for i in range(1, m + 1)] + [('b', i) for i in range(1, m + 1)]
    fs = [('f', e) for e in edges]
    return N, W, T, rnd, fs, d


def initial(N, m, x):
    st = {v: 0 for v in N.th}
    for i in range(1, m + 1):
        st[('b', i)] = x[i - 1]
    st['c'] = 1
    return st


def run(N, T, rnd, fs, st, periods=3):
    """returns list of states after each round (index 0 = initial) and final state"""
    st = dict(st)
    hist = [dict(st)]
    for p in range(periods):
        for r in range(T):
            for v in rnd:
                st[v] = N.br(v, st)
            hist.append(dict(st))
        for v in fs:
            st[v] = N.br(v, st)
        hist.append(dict(st))  # snapshot after project update (marks period end)
    return hist, st


def strict_eq(N, st):
    return all((N.D(v, st) > 0 and st[v] == 1) or (N.D(v, st) < 0 and st[v] == 0) for v in N.th)


def test_instance(m, edges, lists, label, enum_pure=False):
    N, W, T, rnd, fs, d = build(m, edges, lists)
    print(f"-- instance {label}: players={len(N.th)} W={W} T={T}")
    good_limit = True
    good_strict = True
    records = {}
    for x in product([0, 1], repeat=m):
        hist, fin = run(N, T, rnd, fs, initial(N, m, x))
        exp = {v: 0 for v in N.th}
        for i in range(1, m + 1):
            exp[('a', i)] = exp[('b', i)] = x[i - 1]
        for e in edges:
            exp[('f', e)] = int(all(x[i - 1] for i in e))
        if fin != exp:
            good_limit = False
        if not strict_eq(N, fin):
            good_strict = False
        records[x] = hist[:T + 1]  # time 0 and rounds 1..T (before project updates)
    check(f"{label}: limit y(x) as in Lemma 3 for all x", good_limit)
    check(f"{label}: limit strict equilibrium", good_strict)
    # record partitions
    good_rec = True
    for v in N.th:
        for h in range(0, T + 1):
            cls = {}
            for x, hist in records.items():
                key = tuple(hist[t][v] for t in range(h + 1))
                cls.setdefault(key, set()).add(x)
            parts = sorted(sorted(c) for c in cls.values())
            # allowed coordinate sets
            cands = [()] + [(i,) for i in range(1, m + 1)]
            if v[0] == 'out':
                S = lists[v[1]]
                L = min(len(S), max(h - 1, 0))
                cands = [tuple(S[:L])]
            found = False
            for C in cands:
                cl2 = {}
                for x in records:
                    cl2.setdefault(tuple(x[i - 1] for i in C), set()).add(x)
                if sorted(sorted(c) for c in cl2.values()) == parts:
                    found = True
                    break
            if not found:
                good_rec = False
                print("   record mismatch", v, h)
            # projects unchanged through round T
            if v[0] == 'f':
                if any(hist[t][v] != 0 for hist in records.values() for t in range(T + 1)):
                    good_rec = False
    check(f"{label}: each record through round h<=T reveals nothing, one bit, or the stated list prefix", good_rec)
    if enum_pure:
        names = list(N.th)
        cnt = 0
        allgood = True
        for bits in product([0, 1], repeat=len(names)):
            st = dict(zip(names, bits))
            isne = all((N.D(v, st) >= 0 if st[v] == 1 else N.D(v, st) <= 0) for v in names)
            if isne:
                cnt += 1
                xs = tuple(st[('b', i)] for i in range(1, m + 1))
                exp = {v: 0 for v in names}
                for i in range(1, m + 1):
                    exp[('a', i)] = exp[('b', i)] = xs[i - 1]
                for e in edges:
                    exp[('f', e)] = int(all(xs[i - 1] for i in e))
                if st != exp or not strict_eq(N, st):
                    allgood = False
        check(f"{label}: exactly 2^m pure equilibria, all of the form y(x) and strict", cnt == 2 ** m and allgood)
    return N, W, T, rnd, fs, records


# main example of Section 5
N, W, T, rnd, fs, records = test_instance(4, [(1, 2), (2, 3), (3, 4)], [(1, 2), (3, 4), (1, 3)], "path 12,23,34; lists 12,34,13")
# concrete partial history: last output (list 13) through round 3
seq = lambda x: tuple(records[x][t][('out', 2)] for t in range(4))
check("output 13 sequence 0,0,1,1 for x=1010", seq((1, 0, 1, 0)) == (0, 0, 1, 1))
check("output 13 sequence 0,0,1,1 for x=1110", seq((1, 1, 1, 0)) == (0, 0, 1, 1))
same = [x for x in records if seq(x) == (0, 0, 1, 1)]
proj = lambda x: (x[0] * x[1], x[1] * x[2], x[2] * x[3])
check("project triples 000 and 110", proj((1, 0, 1, 0)) == (0, 0, 0) and proj((1, 1, 1, 0)) == (1, 1, 0))
check("four strict limits fit that history", len(same) == 4)

# small instances with full pure-equilibrium enumeration
test_instance(2, [(1, 2)], [(1, 2)], "m=2 edge 12 list 12", enum_pure=True)
test_instance(3, [(1, 2, 3)], [(2,), (1, 3)], "m=3 hyperedge 123 lists 2,13", enum_pure=True)
test_instance(3, [(1, 2), (2, 3)], [(3, 1, 2)], "m=3 path, list 312")
random.seed(7)
for r in range(4):
    m = random.randint(2, 4)
    edges = []
    for k in range(random.randint(1, 3)):
        sz = random.randint(2, m)
        e = tuple(sorted(random.sample(range(1, m + 1), sz)))
        if e not in edges:
            edges.append(e)
    lists = []
    for k in range(random.randint(1, 2)):
        sz = random.randint(1, m)
        lists.append(tuple(random.sample(range(1, m + 1), sz)))
    test_instance(m, edges, lists, f"random {r}: m={m} H={edges} lists={lists}")

# Proposition 1 on random threshold networks
random.seed(3)
good_pot = good_time = good_iso = good_box = True
for trial in range(300):
    n = random.randint(2, 5)
    w = {}
    for i in range(n):
        for j in range(i + 1, n):
            w[(i, j)] = w[(j, i)] = F(random.choice([0, 0, 1, 2, 3]), random.choice([1, 2]))
    th = [F(random.randint(-3, 6), 2) for _ in range(n)]
    word = list(range(n)) + [random.randrange(n) for _ in range(random.randint(0, 3))]
    random.shuffle(word)
    P = len(word)

    def Dfun(i, x):
        return sum(w.get((i, j), 0) * x[j] for j in range(n) if j != i) - th[i]

    def Phi(x):
        return sum(w[(i, j)] * x[i] * x[j] for i in range(n) for j in range(i + 1, n)) - sum(th[i] * x[i] for i in range(n))

    def B(x0):
        x = list(x0)
        steps = 0
        for t in range(P * 2 ** n):
            i = word[t % P]
            d = Dfun(i, x)
            new = 1 if d > 0 else (0 if d < 0 else x[i])
            if new != x[i]:
                before = Phi(x)
                x[i] = new
                if not (Phi(x) - before == abs(d) and abs(d) > 0):
                    return None, None
                steps += 1
        # check equilibrium
        eq = all((Dfun(i, x) >= 0 if x[i] else Dfun(i, x) <= 0) for i in range(n))
        return tuple(x), (steps, eq)

    lim = {}
    for x in product([0, 1], repeat=n):
        y, info = B(x)
        if y is None:
            good_pot = False
            continue
        steps, eq = info
        if steps > 2 ** n - 1 or not eq:
            good_time = False
        lim[x] = y
    for x in lim:
        for y in lim:
            if all(a <= b for a, b in zip(x, y)) and not all(a <= b for a, b in zip(lim[x], lim[y])):
                good_iso = False
    # box test: random box (subset fixed coords), compare extremes vs all
    for k in range(5):
        fixed = {i: random.randint(0, 1) for i in random.sample(range(n), random.randint(0, n))}
        cell = [x for x in lim if all(x[i] == v for i, v in fixed.items())]
        lo = tuple(fixed.get(i, 0) for i in range(n))
        hi = tuple(fixed.get(i, 1) for i in range(n))
        single = len(set(lim[x] for x in cell)) == 1
        if single != (lim[lo] == lim[hi]):
            good_box = False
check("Prop 1: each change raises the potential by |D| (300 random networks)", good_pot)
check("Prop 1: at most 2^n-1 changes and an equilibrium after P*2^n updates", good_time)
check("Prop 1: terminal map isotone", good_iso)
check("Prop 1: box cell identified iff least and greatest starts have equal limits", good_box)
print("RESULT: " + ("PASS" if ok else "FAIL"))
