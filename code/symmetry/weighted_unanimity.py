"""Theorem 22 (weighted unanimity), Section 26: the positive-coverage test, exhaustively.

One project with 2 or 3 member sites, every nonempty family K of terminal bit vectors,
weights in {1, 2, 3}, slack delta on a rational grid in (0, min w) together with the
values w_i/2. At each site the b marginal is 0, 1/2 or 1 (a pure b forces the matching a;
a mixing a forces b = 1/2, and the indifference value of a is then interior because W
dominates). The project plays 1 if sum_i w_i p_bi > theta, 0 if <, any probability if =,
with theta = sum w - delta. Coverage: every vector of K, with the project value
prod_i w_i, gets positive probability. Checks: coverage holds iff the project is constant
on K, or it varies, has exactly one varying input i and delta = w_i/2; and the test agrees
with the unweighted test on every family iff all weights equal 2 delta.
Exact rational arithmetic (fractions). Standard library only.

Run from the repository root:  python3 -I -B code/symmetry/weighted_unanimity.py
"""
import itertools
from fractions import Fraction as Fr

ok = True
ncase = 0
for n in (2, 3):
    vecs = list(itertools.product((0, 1), repeat=n))
    for wts in itertools.product((1, 2, 3), repeat=n):
        mw = min(wts)
        deltas = sorted({Fr(k, 12) * mw for k in range(1, 12)} | {Fr(x, 2) for x in wts if Fr(x, 2) < mw})
        for delta in deltas:
            theta = sum(wts) - delta
            for mask in range(1, 1 << len(vecs)):
                K = [vecs[j] for j in range(len(vecs)) if mask >> j & 1]
                var = [len({v[i] for v in K}) > 1 for i in range(n)]
                fvals = {int(all(v)) for v in K}
                # brute force over supports
                cover = False
                for bs in itertools.product((Fr(0), Fr(1, 2), Fr(1)), repeat=n):
                    # pair coverage
                    if any(bs[i] != Fr(1, 2) and any(v[i] != bs[i] for v in K) for i in range(n)):
                        continue
                    s = sum(wts[i] * bs[i] for i in range(n))
                    if s > theta:
                        fposs = {1}
                    elif s < theta:
                        fposs = {0}
                    else:
                        fposs = {0, 1}
                    if fvals <= fposs:
                        cover = True
                        break
                nvar = sum(var)
                if len(fvals) == 1:
                    claim = True
                else:
                    i = var.index(True) if nvar == 1 else None
                    claim = (nvar == 1 and delta == Fr(wts[i], 2))
                ncase += 1
                if cover != claim:
                    ok = False
                    print("FAIL n=%d w=%s delta=%s K=%s cover=%s claim=%s" % (n, wts, delta, K, cover, claim))
print("cases (weights, slack, family): %d" % ncase)
# agreement with the unweighted test on every family iff all weights equal 2 delta
for n in (2, 3):
    for wts in itertools.product((1, 2, 3), repeat=n):
        mw = min(wts)
        for delta in sorted({Fr(k, 12) * mw for k in range(1, 12)} | {Fr(x, 2) for x in wts if Fr(x, 2) < mw}):
            agree = all(delta == Fr(x, 2) for x in wts)
            # unweighted test: varying project needs exactly one varying input
            vecs = list(itertools.product((0, 1), repeat=n))
            same = True
            for mask in range(1, 1 << len(vecs)):
                K = [vecs[j] for j in range(len(vecs)) if mask >> j & 1]
                var = [len({v[i] for v in K}) > 1 for i in range(n)]
                fv = {int(all(v)) for v in K}
                unw = len(fv) == 1 or sum(var) == 1
                wtd = len(fv) == 1 or (sum(var) == 1 and delta == Fr(wts[var.index(True)], 2))
                if unw != wtd:
                    same = False
                    break
            if same != agree:
                ok = False
                print("agreement criterion fails", wts, delta)
print("agreement with the unweighted test on every family iff all weights = 2 delta:", "ok" if ok else "FAIL")
print("RESULT: PASS" if ok else "RESULT: FAIL")
