"""Proposition 13 (general fair-order test), Section 16: the two-pass extremal argument.

Weighted undirected threshold networks (w_ij = w_ji >= 0, w_ii = 0), D_i(x) =
sum_j w_ij x_j - theta_i; a called player switches only when strictly better (it stays on
ties). Under fair schedules the possible limits from a profile x are the strict-move sinks
reachable from x. On 3000 random networks with 2 to 6 players, integer weights and
half-integer thresholds (so that ties occur; fixed seed), from every profile and with two
random move orders: downward strict moves until none is possible give d, then upward
strict moves give l, which is the least reachable sink; symmetrically for the greatest;
each two-pass sequence uses at most 2N flips; no reachable profile lies below d.
Exact arithmetic. Standard library only.

Run from the repository root:  python3 -I -B code/hidden_order/fair_order_test.py
"""
import itertools
import random

rng = random.Random(1813)
ok = True
ntests = 0


def D(i, x, w, th):
    return sum(w[i][j] * x[j] for j in range(len(x))) - th[i]


def strict_moves(x, w, th):
    out = []
    for i in range(len(x)):
        d = D(i, x, w, th)
        if (x[i] == 0 and d > 0) or (x[i] == 1 and d < 0):
            y = list(x)
            y[i] = 1 - x[i]
            out.append(tuple(y))
    return out


def reach(x, w, th):
    seen = {x}
    stack = [x]
    while stack:
        z = stack.pop()
        for y in strict_moves(z, w, th):
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return seen


def one_pass(x, w, th, direction, order_rng):
    x = list(x)
    flips = 0
    while True:
        cand = [i for i in range(len(x))
                if (direction == "down" and x[i] == 1 and D(i, x, w, th) < 0)
                or (direction == "up" and x[i] == 0 and D(i, x, w, th) > 0)]
        if not cand:
            return tuple(x), flips
        i = order_rng.choice(cand)
        x[i] = 1 - x[i]
        flips += 1


for trial in range(3000):
    N = rng.randint(2, 6)
    w = [[0] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            w[i][j] = w[j][i] = rng.choice([0, 0, 1, 2, 3])
    # thresholds on the half-integer grid so that ties occur
    th = [rng.choice(range(-1, 2 * sum(w[i]) + 2)) / 2 for i in range(N)]
    for x in itertools.product((0, 1), repeat=N):
        R = reach(x, w, th)
        sinks = [y for y in R if not strict_moves(y, w, th)]
        lo = tuple(min(y[i] for y in sinks) for i in range(N))
        hi = tuple(max(y[i] for y in sinks) for i in range(N))
        for rep in range(2):
            orng = random.Random(trial * 1000 + rep)
            d, f1 = one_pass(x, w, th, "down", orng)
            l, f2 = one_pass(d, w, th, "up", orng)
            u, g1 = one_pass(x, w, th, "up", orng)
            g, g2 = one_pass(u, w, th, "down", orng)
            ntests += 1
            good = (l in sinks and l == lo and g in sinks and g == hi
                    and f1 + f2 <= 2 * N and g1 + g2 <= 2 * N
                    and all(all(y[i] >= d[i] for i in range(N)) for y in R))
            if not good:
                ok = False
                print("FAIL", N, w, th, x, d, l, lo, g, hi)
                break
print("profiles tested (with two random move orders each): %d" % ntests)
print("RESULT: PASS" if ok else "RESULT: FAIL")
