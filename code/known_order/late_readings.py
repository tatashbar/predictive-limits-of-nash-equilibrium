"""Section 8 (readings after project decisions), Theorem 6 (criterion) and Theorem 8 (all-zero transcript), exhaustively.

For every labelled simple graph H on 1 to 4 sites, every set D of sites read directly and
every set P of edge projects read after their first update, the starts x in {0,1}^m are
grouped by their transcript (the bits of D and the AND values of the projects in P). For
every feasible transcript (cell) the program checks:
  1. Section 8: with the fixed ones, the variable sites U and the forbidden family F of
     read projects equal to zero inside U, the cell is exactly {ones + y : y a subset of U
     containing no member of F}, so the feasible sets of ones are the independent sets
     of F;
  2. Theorem 6, criterion of positive coverage: a single Nash report gives positive mass
     to every limit of the cell iff every edge inside U is a member of F. The left side is
     decided independently and exactly by z3 (rational arithmetic) on the whole game
     (pairs a_i, b_i with weight W = 2 d_max + 1 and thresholds W/2 and (W + d_i)/2,
     unanimity projects with threshold 3/2): some Nash equilibrium, mixed or pure, gives
     positive probability to the target profile y(x) of every start x of the cell;
  3. Theorem 8, first step of the proof: for a fixed probe set (D, P), every transcript is
     covered iff the all-zero transcript is covered iff every edge with no end in D is
     read.
The z3 decisions are made once per (graph, cell) up to a relabelling of the sites. The
program prints the number of graphs, probe sets and feasible transcripts for each number
of sites and in total.
Needs z3-solver.

Run from the repository root:  python3 -I -B code/known_order/late_readings.py
"""
import itertools
from fractions import Fraction as F

import z3

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def subsets(seq):
    seq = list(seq)
    for k in range(len(seq) + 1):
        for c in itertools.combinations(seq, k):
            yield frozenset(c)


def rv(q):
    return z3.RealVal(f"{q.numerator}/{q.denominator}")


def coverable(m, E, cell):
    """Exact decision: is there a Nash equilibrium of the pair and project game that gives
    positive probability to the target profile of every start in the cell?"""
    d = {i: sum(1 for e in E if i in e) for i in range(m)}
    W = 2 * max(list(d.values()) + [0]) + 1
    th, w = {}, {}
    for i in range(m):
        th[("a", i)] = F(W, 2)
        th[("b", i)] = F(W + d[i], 2)
        w.setdefault(("a", i), {})[("b", i)] = W
        w.setdefault(("b", i), {})[("a", i)] = W
    for e in E:
        th[("f", e)] = F(3, 2)
        w.setdefault(("f", e), {})
        for i in e:
            w[("f", e)][("b", i)] = 1
            w[("b", i)][("f", e)] = 1
    s = z3.Solver()
    p = {v: z3.Real(str(v)) for v in th}
    for v in th:
        D = z3.Sum([rv(F(wt)) * p[u] for u, wt in w[v].items()]) - rv(th[v])
        s.add(p[v] >= 0, p[v] <= 1, z3.Implies(p[v] > 0, D >= 0), z3.Implies(p[v] < 1, D <= 0))
        vals = set()
        for x in cell:
            if v[0] in "ab":
                vals.add(int(v[1] in x))
            else:
                vals.add(int(v[1] <= x))
        if 1 in vals:
            s.add(p[v] > 0)
        if 0 in vals:
            s.add(p[v] < 1)
    return s.check() == z3.sat


def canonical(m, E, cell):
    """Least relabelled copy of (graph, cell); coverage is invariant under relabelling."""
    best = None
    for perm in itertools.permutations(range(m)):
        cand = (tuple(sorted(tuple(sorted(perm[i] for i in e)) for e in E)),
                tuple(sorted(tuple(sorted(perm[i] for i in x)) for x in cell)))
        if best is None or cand < best:
            best = cand
    return best


total = {"graphs": 0, "probe sets": 0, "transcripts": 0}
good_cells = good_crit = good_zero = True
memo = {}      # (graph, cell) -> coverage
decided = {}   # canonical form under relabelling of the sites -> coverage (one z3 call each)
for m in range(1, 5):
    V = list(range(m))
    states = list(subsets(V))
    pairs = list(itertools.combinations(V, 2))
    n_graphs = n_plans = n_cells = 0
    for Eset in subsets(pairs):
        E = tuple(sorted((frozenset(e) for e in Eset), key=sorted))
        n_graphs += 1
        for Dset in subsets(V):
            for P in subsets(E):
                n_plans += 1
                cells = {}
                for x in states:
                    key = (x & Dset, frozenset(e for e in P if e <= x))
                    cells.setdefault(key, set()).add(x)
                all_cov = True
                for cell in cells.values():
                    n_cells += 1
                    ones = frozenset.intersection(*cell)
                    U = frozenset.union(*cell) - ones
                    Fam = [e for e in P if e <= U]
                    expected = {ones | y for y in subsets(sorted(U)) if not any(f <= y for f in Fam)}
                    if expected != cell:
                        good_cells = False
                        print("   cell mismatch", m, E, Dset, P, cell)
                    k = (E, frozenset(cell))
                    if k not in memo:
                        c = canonical(m, E, cell)
                        if c not in decided:
                            decided[c] = coverable(m, E, cell)
                        memo[k] = decided[c]
                    cov = memo[k]
                    crit = all(e in P for e in E if e <= U)
                    if cov != crit:
                        good_crit = False
                        print("   criterion mismatch", m, E, Dset, P, cell, cov, crit)
                    all_cov &= cov
                zero_cell = cells[(frozenset(), frozenset())]
                zero_cov = memo[(E, frozenset(zero_cell))]
                if not (all_cov == zero_cov == all(e in P for e in E if not (e & Dset))):
                    good_zero = False
                    print("   all-zero transcript mismatch", m, E, Dset, P)
    print(f"m = {m}: {n_graphs} labelled graphs, {n_plans} probe sets (D, P), {n_cells} feasible transcripts")
    total["graphs"] += n_graphs
    total["probe sets"] += n_plans
    total["transcripts"] += n_cells
print("total:", ", ".join(f"{v} {k}" for k, v in total.items()),
      f"({len(memo)} distinct (graph, cell) pairs, {len(decided)} exact z3 decisions up to relabelling)")
check("Section 8: every cell is the set of independent sets of the read zero projects inside U, shifted by the fixed ones", good_cells)
check("Theorem 6: exact Nash coverage (z3) iff every edge inside U is read (and then read zero)", good_crit)
check("Theorem 8: a probe set covers every transcript iff it covers the all-zero transcript iff it reads every edge outside D", good_zero)
print("RESULT: " + ("PASS" if ok else "FAIL"))
