"""Proposition 32 (no-regret learning with one possible mismatch), Section 37.

The two monitored procedures in the opening game (payoff 1 at AA, 1/2 at BB, 0 otherwise,
for both players). Checks, in exact rational arithmetic (fractions):
  (a) joint play: deterministic, at most one mismatch, settles at AA or BB; the two
      permissions give different limits exactly when the simulated program halts;
  (b) against every opponent action sequence of length 12 (all 2^12), for both roles,
      four programs and both permissions: at most two mismatches before the first failed
      check, so the regret on that prefix is at most 2; in the fallback (multiplicative
      weights in fresh epochs of length H = 1, 2, 4, ... with eta = 2^-ceil(log2(H)/2))
      the mixed regret of each epoch of l dates is at most ln2/eta + l eta/2 (checked with
      the rational lower bound 6931/10000 for ln 2);
  (c) the sum of the epoch bounds is at most 6 sqrt(T + 1) for T = 2^K - 1, K <= 20.
Standard library only.

Run from the repository root:  python3 -I -B code/learning/regret.py
"""
from fractions import Fraction as Fr
import itertools

U = {('A', 'A'): Fr(1), ('B', 'B'): Fr(1, 2), ('A', 'B'): Fr(0), ('B', 'A'): Fr(0)}
LN2_LOW = Fr(6931, 10000)


def eta_for(H):
    k = H.bit_length() - 1  # H = 2^k
    return Fr(1, 2 ** ((k + 1) // 2))


def p1_planned(t, halt, perm):
    # one simulation step per date; halt detected at date `halt`; B from the next date
    return 'B' if (perm and halt is not None and t > halt) else 'A'


def run(role, halt, perm, opp):
    """role 1 or 2 plays the monitored procedure against the fixed sequence `opp`.
    Returns (ok_prefix, mixed regret bound check, list of per-step data)."""
    T = len(opp)
    own_hist, opp_hist = [], []
    fallback_from = None
    mism_prefix = 0
    payoff_prefix = Fr(0)
    cf_prefix = {'A': Fr(0), 'B': Fr(0)}
    epochs = []  # list of (eta, list of (x_A, y))
    t = 1
    while t <= T:
        y = opp[t - 1]
        if fallback_from is None:
            if role == 1:
                a = p1_planned(t, halt, perm)
            else:
                a = 'A' if t == 1 else opp_hist[-1]
            own_hist.append(a)
            opp_hist.append(y)
            payoff_prefix += U[(a, y)]
            for i in 'AB':
                cf_prefix[i] += U[(i, y)]
            if a != y:
                mism_prefix += 1
            # monitoring
            if role == 1:
                expected = 'A' if t == 1 else own_hist[-2]
                violated = (y != expected)
            else:
                s = ''.join(opp_hist)
                violated = ('BA' in s)
            if violated:
                fallback_from = t + 1
            t += 1
        else:
            # multiplicative weights in fresh epochs H = 1, 2, 4, ...
            H = 1
            while t <= T:
                eta = eta_for(H)
                w = {'A': Fr(1), 'B': Fr(1)}
                ep = []
                for _ in range(H):
                    if t > T:
                        break
                    y = opp[t - 1]
                    x = w['A'] / (w['A'] + w['B'])
                    ep.append((x, y))
                    for i in 'AB':
                        w[i] *= 1 + eta * U[(i, y)]
                    t += 1
                epochs.append((eta, ep))
                H *= 2
    ok = mism_prefix <= 2
    # prefix regret against each fixed action
    ok &= all(cf_prefix[i] - payoff_prefix <= 2 for i in 'AB')
    # epoch bounds
    total_bound = Fr(2)
    for eta, ep in epochs:
        l = len(ep)
        mixed = sum(x * U[('A', y)] + (1 - x) * U[('B', y)] for x, y in ep)
        for i in 'AB':
            reg = sum(U[(i, y)] for _, y in ep) - mixed
            ok &= reg <= LN2_LOW / eta + l * eta / 2
        total_bound += 1 / eta + l * eta / 2
    return ok, total_bound


def main():
    ok = True
    # (a) joint play
    for halt in [None] + list(range(1, 9)):
        limits = set()
        for perm in (0, 1):
            h1, h2 = [], []
            T = 20
            for t in range(1, T + 1):
                a1 = p1_planned(t, halt, perm)
                a2 = 'A' if t == 1 else h1[-1]
                h1.append(a1)
                h2.append(a2)
            # no monitor fires
            ok &= all(h2[t] == ('A' if t == 0 else h1[t - 1]) for t in range(T))
            ok &= 'BA' not in ''.join(h1)
            mism = sum(1 for x, y in zip(h1, h2) if x != y)
            ok &= mism <= 1
            ok &= h1[-1] == h2[-1] and h1[-3:] == h1[-1:] * 3
            limits.add(h1[-1] + h2[-1])
        ok &= (len(limits) == 2) == (halt is not None)
    print("(a) joint play: at most one mismatch, limit AA or BB, two limits iff the program halts:", ok)
    # (b) all opponent sequences
    T = 12
    runs = 0
    worst = Fr(0)
    for role in (1, 2):
        for halt in (None, 1, 3, 6):
            for perm in (0, 1):
                for opp in itertools.product('AB', repeat=T):
                    good, tb = run(role, halt, perm, opp)
                    ok &= good
                    runs += 1
    print("(b) %d runs (both roles, 4 programs, 2 permissions, all 2^%d opponent sequences):" % (runs, T),
          "prefix regret <= 2 and every epoch within ln2/eta + l*eta/2:", ok)
    # growth of the bound: sum over epochs up to T of (ln2/eta + H eta/2) is O(sqrt T)
    for K in range(1, 21):
        Tk = 2 ** K - 1
        s = sum(Fr(7, 10) / eta_for(2 ** k) + 2 ** k * eta_for(2 ** k) / 2 for k in range(K))
        # s rational, compare s^2 <= 36 (T+1) exactly
        ok &= s * s <= 36 * (Tk + 1)
    print("sum of epoch bounds <= 6 sqrt(T+1) for T = 2^K - 1, K <= 20:", ok)
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
