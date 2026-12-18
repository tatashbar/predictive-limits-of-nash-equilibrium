"""The gap amplification of Section 35 and the arithmetic of Theorem 31 (Section 36).

Checks, in exact rational arithmetic (fractions):
  (1) the map p -> p/2 + (1 - lambda)/2 with lambda = 1/7 sends p > 1/7 to p' > 1/2 and
      p <= 1/7 to p' <= 1/2 (grid of 701 rationals);
  (2) a trial with words of probabilities p_i: with probability a test "all accept", with
      probability 1 - a test "all reject"; if every p_i <= 1/2 the accepted share of the
      absorbed mass is at most a, hence the total acceptance (any number of trials,
      unfinished trials not accepted) is at most a (3000 random trial sequences, fixed
      seed);
  (3) if one p > 1/2, k copies per trial give the ratio ((1 - a)/a)((1 - p)/p)^k of
      rejected to accepted mass, and repetition drives the undecided mass to zero: the
      acceptance exceeds 1 - eps (three cases; (1 - x)^R <= 1/(1 + R x));
  (4) Theorem 31: survival of the centre at zero is the product of the successive
      acceptance probabilities; factors at most a give survival zero; errors eps 2^-j give
      survival at least 1 - eps; the radii pairs (R_U, R_N) are (0, 0) and, in the limit,
      (1/2, 1).
Standard library only.

Run from the repository root:  python3 -I -B code/learning/amplification.py
"""
from fractions import Fraction as Fr
import itertools
import random


def trial_run(ps, a, reps):
    """Exact acceptance probability after `reps` repetitions of the same trial."""
    acc_t = a
    rej_t = 1 - a
    for p in ps:
        acc_t *= p
        rej_t *= 1 - p
    und = 1 - acc_t - rej_t
    acc = Fr(0)
    reach = Fr(1)
    for _ in range(reps):
        acc += reach * acc_t
        reach *= und
    return acc, acc_t, rej_t, reach


def main():
    ok = True
    rng = random.Random(7)
    lam = Fr(1, 7)
    for k in range(0, 701):
        p = Fr(k, 700)
        pp = p / 2 + (1 - lam) / 2
        ok &= (pp > Fr(1, 2)) == (p > lam)
    print("(1) p > 1/7 iff p/2 + 3/7 > 1/2 on a grid of 701 rationals:", ok)

    # (2) all p_i <= 1/2: accepted share <= a, total acceptance <= a
    cnt = 0
    for _ in range(3000):
        a = Fr(rng.randint(1, 49), 100)
        m = rng.randint(1, 4)
        ps = [Fr(rng.randint(0, 50), 100) for _ in range(m)]
        acc, at, rt, und = trial_run(ps, a, rng.randint(1, 30))
        if at + rt > 0:
            ok &= at / (at + rt) <= a
        ok &= acc <= a
        # mixtures of different trials: acceptance <= a as well
        acc2 = Fr(0)
        reach = Fr(1)
        for _ in range(rng.randint(1, 6)):
            m = rng.randint(1, 3)
            ps = [Fr(rng.randint(0, 50), 100) for _ in range(m)]
            _, at, rt, _ = trial_run(ps, a, 1)
            acc2 += reach * at
            reach *= 1 - at - rt
        ok &= acc2 <= a
        cnt += 1
    print("(2) %d random trial sequences with all p_i <= 1/2: acceptance <= a:" % cnt, ok)

    # (3) one p > 1/2: ratio formula and acceptance close to 1
    for a, p, eps in [(Fr(1, 10), Fr(51, 100), Fr(1, 100)), (Fr(1, 100), Fr(3, 5), Fr(1, 1000)),
                      (Fr(1, 3), Fr(4, 7), Fr(1, 50))]:
        found = None
        for k in range(1, 400):
            acc_t = a * p ** k
            rej_t = (1 - a) * (1 - p) ** k
            ok &= rej_t / acc_t == ((1 - a) / a) * ((1 - p) / p) ** k
            if acc_t / (acc_t + rej_t) > 1 - eps / 2:
                # R repetitions: acceptance = share * (1 - und^R) exactly, and
                # und^R = (1-x)^R <= 1/(1+R x) with x = acc_t + rej_t
                x = acc_t + rej_t
                share = acc_t / x
                R = int((2 / eps - 1) / x) + 1
                bound_und = 1 / (1 + R * x)
                ok &= bound_und <= eps / 2
                lower = share * (1 - bound_und)
                if R <= 2000:  # direct exact iteration agrees with the closed form
                    acc, _, _, _ = trial_run([p] * k, a, R)
                    ok &= acc == share * (1 - (1 - x) ** R)
                found = (k, R, lower)
                ok &= lower > 1 - eps
                break
        ok &= found is not None
        print("(3) a=%s p=%s: k=%d copies, %d repetitions give acceptance > 1-%s: %s"
              % (a, p, found[0], found[1], eps, found[2] > 1 - eps))

    # (4) Theorem 31 survival products
    a = Fr(1, 10)
    surv = Fr(1)
    for t in range(40):
        surv *= a
    ok &= surv < Fr(1, 10 ** 39)
    eps = Fr(1, 100)
    surv = Fr(1)
    for j in range(1, 60):
        surv *= 1 - eps / 2 ** j
    ok &= surv >= 1 - eps
    print("(4) survival <= a^t -> 0; with errors eps 2^-j the product stays >= 1 - eps:", ok)

    # radii: attainable P(111) values. Case value <= a: only {1}. Case value one:
    # contains 1 (immediate rejection) and values below any eps.
    atoms = list(itertools.product((0, 1), repeat=3))
    eqs = [(Fr(0), Fr(0), Fr(0)), (Fr(2, 3), Fr(1), Fr(1, 2)), (Fr(1), Fr(1), Fr(1))]

    def mass(e, at):
        m = Fr(1)
        for x, b in zip(e, at):
            m *= x if b == 1 else 1 - x
        return m

    def tv_prod(e, p):
        q = {at: Fr(0) for at in atoms}
        q[(0, 0, 0)] = 1 - p
        q[(1, 1, 1)] = p
        return sum(abs(mass(e, at) - q[at]) for at in atoms) / 2

    RN1 = min(max(tv_prod(e, p) for p in [Fr(1)]) for e in eqs)
    ok &= RN1 == 0
    for small in (Fr(1, 10), Fr(1, 1000), Fr(1, 10 ** 6)):
        P = [Fr(1), small]
        RU = (max(P) - min(P)) / 2
        RN = min(max(tv_prod(e, p) for p in P) for e in eqs)
        ok &= RN >= 1 - small
        print("    value-one case with inf P(111) <= %s: R_U >= %s, R_N = %s" % (small, RU, RN))
    print("(4) pairs (R_U, R_N): (0,0) when the value is <= a; (1/2, 1) in the limit when the value is one")
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
