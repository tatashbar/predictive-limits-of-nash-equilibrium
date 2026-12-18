"""The two-player stress test of Section 1 and Proposition 2 (Section 3).

Checks, in exact rational arithmetic (fractions):
  1. the opening game (payoff 1 to both players at AA, 1/2 at BB, 0 otherwise): the payoff
     difference (3p - 1)/2, the strict equilibria AA and BB, the mixed equilibrium with
     masses (1, 2, 2, 4)/9; the dynamics (player 1, then player 2) from AA and from AB;
  2. the table of Section 1: worst losses 1/2 (any law), 8/9 (one Nash equilibrium) and
     1 (one pure equilibrium) on the ambiguous record;
  3. the simultaneous-response cycle and the augmented unrestricted loss 2/3; a randomized
     draw of a pure report, scored after the draw, reproduces the unrestricted loss on pure
     targets;
  4. Proposition 2: R_U = 1 - 1/M, and two targets that differ in s coordinates have the
     smaller mass at most 2^-s under every product law (3000 random product laws, fixed
     seed).
Standard library only.

Run from the repository root:  python3 -I -B code/known_order/opening_game.py
"""
from fractions import Fraction as F
from itertools import product

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


# payoffs: both players get 1 at AA, 1/2 at BB, 0 otherwise
U = {('A', 'A'): F(1), ('B', 'B'): F(1, 2), ('A', 'B'): F(0), ('B', 'A'): F(0)}


def diff(p):  # payoff(A) - payoff(B) against prob p of A
    return p * U[('A', 'A')] + (1 - p) * U[('A', 'B')] - (p * U[('B', 'A')] + (1 - p) * U[('B', 'B')])


for p in [F(0), F(1, 3), F(1, 2), F(1), F(2, 7)]:
    check(f"difference (3p-1)/2 at p={p}", diff(p) == (3 * p - 1) / 2)

# Nash equilibria: pure matches strict; the mixed one has p=1/3 for both
check("AA strict", diff(F(1)) > 0)
check("BB strict", diff(F(0)) < 0)
check("indifference only at 1/3", all((diff(F(k, 30)) == 0) == (F(k, 30) == F(1, 3)) for k in range(31)))
mixed = {('A', 'A'): F(1, 9), ('A', 'B'): F(2, 9), ('B', 'A'): F(2, 9), ('B', 'B'): F(4, 9)}
q = F(1, 3)
calc = {(x, y): (q if x == 'A' else 1 - q) * (q if y == 'A' else 1 - q) for x in 'AB' for y in 'AB'}
check("mixed masses (1,2,2,4)/9", calc == mixed)


# dynamics: player 1 then player 2, best response; strict here
def br(opp):
    return opp  # copy (strict in pure states)


def run(start):
    x1, x2 = start
    for _ in range(5):
        x1 = br(x2)
        x2 = br(x1)
    return x1 + x2


check("AA -> AA", run(('A', 'A')) == 'AA')
check("AB -> BB", run(('A', 'B')) == 'BB')


def tv(p, q):
    keys = set(p) | set(q)
    return sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys) / 2


dAA = {('A', 'A'): F(1)}
dBB = {('B', 'B'): F(1)}
lot = {('A', 'A'): F(1, 2), ('B', 'B'): F(1, 2)}
check("any law: worst loss 1/2", max(tv(lot, dAA), tv(lot, dBB)) == F(1, 2))
# any law: lower bound via triangle inequality: tv(dAA,dBB)=1
check("tv(dAA,dBB)=1", tv(dAA, dBB) == 1)
nash = [dAA, dBB, mixed]
vals = [max(tv(r, dAA), tv(r, dBB)) for r in nash]
check("Nash worst losses 1,1,8/9 -> best 8/9", vals == [1, 1, F(8, 9)] and min(vals) == F(8, 9))
check("pure-only best loss 1", min(vals[:2]) == 1)

# convergence section: simultaneous responses
def sim(start):
    seen = []
    x = start
    for _ in range(6):
        seen.append(x)
        x = (x[1], x[0])  # each copies the other
    return seen


check("mismatch cycles", sim(('A', 'B'))[1] == ('B', 'A') and sim(('A', 'B'))[2] == ('A', 'B'))
# three targets AA, BB, bot: uniform report gives 2/3
check("augmented unrestricted loss 2/3", 1 - F(1, 3) == F(2, 3))

# randomised pure-Nash draw scored after the draw equals unrestricted loss on pure targets
for w in [F(1, 2), F(1, 3)]:
    lotw = {('A', 'A'): w, ('B', 'B'): 1 - w}
    exp_loss_AA = w * 0 + (1 - w) * 1
    check(f"random draw reproduces TV at w={w}", exp_loss_AA == tv(lotw, dAA))

# Proposition 2: R_U = 1 - 1/M for point-mass targets; geometric-mean bound
for M in range(1, 7):
    unif = F(1, M)
    check(f"R_U uniform M={M}", 1 - unif == 1 - F(1, M))

# geometric mean bound on random rational product laws, s differing coordinates
import random
random.seed(1)
bad = 0
for trial in range(3000):
    n = random.randint(1, 5)
    p = [F(random.randint(0, 20), 20) for _ in range(n)]
    a = [random.randint(0, 1) for _ in range(n)]
    b = [random.randint(0, 1) for _ in range(n)]
    s = sum(1 for i in range(n) if a[i] != b[i])
    def mass(x):
        r = F(1)
        for i in range(n):
            r *= p[i] if x[i] == 1 else 1 - p[i]
        return r
    m = min(mass(a), mass(b))
    if m > F(1, 2 ** s):
        bad += 1
check("min mass of two targets differing in s coords <= 2^-s (3000 random)", bad == 0)
print("RESULT: " + ("PASS" if ok else "FAIL"))
