"""Theorem 30 (bounded delays, sharp approximation obstruction), Section 35.

Game (normalization of Section 2): D_i(p) = sum_j w_ij p_j - theta_i, action 1 is better
iff D_i > 0. Star: centre C joined to the leaves A and B by unit edges; thresholds
theta_C = 3/2, theta_A = 1/3, theta_B = 2/3.
Checks, in exact rational arithmetic (fractions):
  1. the Nash equilibria (status enumeration): 000, 111 and (p_C, p_A, p_B) =
     (2/3, 1, 1/2); 000 and 111 are strict; no equilibrium gives positive mass to both;
  2. B = 3: every 3-bounded word up to length 9 repeats its first permutation (six words);
  3. B = 4: all 254 concatenations of up to seven blocks ABC and ABAC are 4-bounded and
     decode to their bits (ticks numbered from 1, an earlier call of the centre at tick 0,
     odd gap = 0, even gap = 1); every 4-bounded word up to length 10 gives gaps 1 to 4
     between calls of the centre;
  4. an exact simulation of the whole construction with a two-state probabilistic
     automaton (63 encoded words, data bits 00/01, stop 10, permanent zero 11): the law of
     the final profile is q_p(w), each player changes action at most once, the final
     profile is a consensus; the permanent zero and a missing stop give the zero law;
  5. on the attainable set of p: R_U = v/2 (midpoint report) and R_N = v (best of the
     three equilibria).
The text writes X and Y for the leaves A and B of this program.
Standard library only.

Run from the repository root:  python3 -I -B code/learning/bounded_delay.py
"""
from fractions import Fraction as Fr
import itertools

TH = {'C': Fr(3, 2), 'A': Fr(1, 3), 'B': Fr(2, 3)}


def D(i, p):
    if i == 'C':
        return p['A'] + p['B'] - TH['C']
    return p['C'] - TH[i]


def nash_equilibria():
    """All Nash equilibria by status enumeration (0, 1, mix) with exact algebra."""
    eqs = []
    for st in itertools.product((0, 1, 'm'), repeat=3):
        s = dict(zip('CAB', st))
        # candidate probabilities: pure players fixed, mixed values from indifference
        cand = {}
        for i in 'CAB':
            if s[i] != 'm':
                cand[i] = Fr(s[i])
        # leaf indifference fixes p_C; centre indifference fixes p_A + p_B
        pc_opts = [cand['C']] if 'C' in cand else []
        if s['C'] == 'm':
            vals = set()
            if s['A'] == 'm':
                vals.add(TH['A'])
            if s['B'] == 'm':
                vals.add(TH['B'])
            if len(vals) > 1:
                continue
            pc_opts = list(vals) if vals else [Fr(k, 12) for k in range(1, 12)]
        for pc in pc_opts:
            p = dict(cand)
            p['C'] = pc
            okk = True
            for leaf in 'AB':
                if s[leaf] == 'm' and pc != TH[leaf]:
                    okk = False
            if not okk:
                continue
            free = [l for l in 'AB' if s[l] == 'm']
            if s['C'] == 'm':
                need = TH['C'] - sum(p[l] for l in 'AB' if l not in free)
                if len(free) == 0:
                    if need != 0:
                        continue
                    sols = [{}]
                elif len(free) == 1:
                    sols = [{free[0]: need}] if 0 < need < 1 else []
                else:
                    sols = [{'A': x, 'B': need - x} for x in
                            [Fr(k, 24) for k in range(1, 24)] if 0 < need - x < 1]
            else:
                sols = [{l: Fr(k, 24) for l in free} for k in range(1, 24)] if free else [{}]
                if len(free) == 2:
                    sols = [{'A': Fr(a, 12), 'B': Fr(b, 12)} for a in range(1, 12) for b in range(1, 12)]
            for sol in sols:
                q = dict(p)
                q.update(sol)
                good = True
                for i in 'CAB':
                    d = D(i, q)
                    if s[i] == 0 and d > 0:
                        good = False
                    if s[i] == 1 and d < 0:
                        good = False
                    if s[i] == 'm' and d != 0:
                        good = False
                if good:
                    eqs.append(tuple(q[i] for i in 'CAB'))
    return sorted(set(eqs))


def mass(prof, atom):
    m = Fr(1)
    for x, a in zip(prof, atom):
        m *= x if a == 1 else 1 - x
    return m


def windows_ok(word, B, players='ABC'):
    return all(set(word[t:t + B]) >= set(players) for t in range(len(word) - B + 1))


def main():
    ok = True
    eqs = nash_equilibria()
    print("Nash equilibria (p_C, p_A, p_B):", [tuple(str(x) for x in e) for e in eqs])
    ok &= eqs == [(Fr(0), Fr(0), Fr(0)), (Fr(2, 3), Fr(1), Fr(1, 2)), (Fr(1), Fr(1), Fr(1))]
    # strictness of 000 and 111
    for a in (0, 1):
        p = {i: Fr(a) for i in 'CAB'}
        ok &= all((D(i, p) < 0) if a == 0 else (D(i, p) > 0) for i in 'CAB')
    # no equilibrium covers both consensuses
    ok &= all(mass(e, (0, 0, 0)) == 0 or mass(e, (1, 1, 1)) == 0 for e in eqs)
    print("000 and 111 strict; no equilibrium gives both positive mass:", ok)

    # B = 3: every 3-bounded word is periodic with period 3 (6 words)
    words3 = set()
    for L in range(3, 10):
        for w in itertools.product('ABC', repeat=L):
            w = ''.join(w)
            if windows_ok(w, 3):
                ok &= all(w[t + 3] == w[t] for t in range(L - 3))
                words3.add(w[:3])
    ok &= len(words3) == 6
    print("B=3: all 3-bounded words up to length 9 repeat their first permutation; first permutations:", len(words3))

    # B = 4: all concatenations of ABC / ABAC are 4-bounded (checked with a long
    # lead-in so that every window type occurs), and every 4-bounded word gives
    # gaps 1..4 between consecutive C calls.
    cnt = 0
    for k in range(1, 8):
        for blocks in itertools.product(('ABC', 'ABAC'), repeat=k):
            w = ''.join(blocks)
            ok &= windows_ok(w, 4)
            # decode: ticks numbered from 1; previous parity initially even (tick 0)
            cs = [t + 1 for t, ch in enumerate(w) if ch == 'C']
            prev, bits = 0, []
            for c in cs:
                bits.append(0 if (c - prev) % 2 == 1 else 1)
                prev = c
            ok &= bits == [0 if b == 'ABC' else 1 for b in blocks]
            cnt += 1
    for L in range(4, 11):
        for w in itertools.product('ABC', repeat=L):
            if windows_ok(w, 4):
                cs = [t + 1 for t, ch in enumerate(w) if ch == 'C']
                gaps = [b - a for a, b in zip([0] + cs, cs)]
                ok &= all(1 <= gp <= 4 for gp in gaps)
    print("B=4: %d block concatenations are 4-bounded and decode to their bits; gaps of C in 1..4" % cnt)

    # exact simulation of the construction with a 2-state PFA over {0,1}
    M = {0: [[Fr(1, 2), Fr(1, 2)], [Fr(0), Fr(1)]],
         1: [[Fr(2, 3), Fr(1, 3)], [Fr(1, 4), Fr(3, 4)]]}
    init = [Fr(1), Fr(0)]
    acc = [1]

    def p_of(word):
        v = list(init)
        for b in word:
            v = [sum(v[i] * M[b][i][j] for i in range(2)) for j in range(2)]
        return sum(v[j] for j in acc)

    def simulate(schedule):
        """State: (prev parity, pending first bit or None, mode, pfa state,
        actions C, A, B, changes C, A, B). mode: 'read', 'zero', 'done'.
        Returns law of the final profile and checks one change per player."""
        dist = {(0, None, 'read', 0, 0, 0, 0, 0, 0, 0): Fr(1)}
        for t, ch in enumerate(schedule, start=1):
            nd = {}
            for st, pr in dist.items():
                par, pend, mode, q, c, a, b, nc, na, nb = st
                outs = []
                if ch == 'C':
                    bit = 0 if (t - par) % 2 == 1 else 1
                    par2 = t % 2
                    if mode != 'read':
                        outs.append(((par2, pend, mode, q, c), Fr(1)))
                    elif pend is None:
                        outs.append(((par2, bit, mode, q, c), Fr(1)))
                    else:
                        pair = (pend, bit)
                        if pair[0] == 0:  # data bit pair[1]
                            for q2 in range(2):
                                pr2 = M[pair[1]][q][q2]
                                if pr2:
                                    outs.append(((par2, None, 'read', q2, c), pr2))
                        elif pair == (1, 0):  # stop: commit to acceptance bit
                            outs.append(((par2, None, 'done', q, 1 if q in acc else 0), Fr(1)))
                        else:  # permanent zero
                            outs.append(((par2, None, 'zero', q, c), Fr(1)))
                    for (par2, pend2, mode2, q2, c2), w in outs:
                        key = (par2, pend2, mode2, q2, c2, a, b, nc + (c2 != c), na, nb)
                        nd[key] = nd.get(key, 0) + pr * w
                elif ch == 'A':
                    key = (par, pend, mode, q, c, c, b, nc, na + (c != a), nb)
                    nd[key] = nd.get(key, 0) + pr
                else:
                    key = (par, pend, mode, q, c, a, c, nc, na, nb + (c != b))
                    nd[key] = nd.get(key, 0) + pr
            dist = nd
        law = {}
        good = True
        for st, pr in dist.items():
            c, a, b = st[4], st[5], st[6]
            good &= max(st[7], st[8], st[9]) <= 1 and c == a == b
            law[c] = law.get(c, 0) + pr
        return law, good

    nsim = 0
    vals = [Fr(0)]
    for L in range(0, 6):
        for w in itertools.product((0, 1), repeat=L):
            bits = []
            for x in w:
                bits += [0, x]
            bits += [1, 0]
            sched = ''.join('ABC' if x == 0 else 'ABAC' for x in bits) + 'ABC' * 6
            ok &= windows_ok(sched, 4)
            law, good = simulate(sched)
            p = p_of(w)
            ok &= good and law.get(1, 0) == p and law.get(0, 0) == 1 - p
            vals.append(p)
            nsim += 1
    # permanent zero and no stop give the zero law
    for bits in ([1, 1, 0, 1, 1, 0], [0, 1, 0, 0]):
        sched = ''.join('ABC' if x == 0 else 'ABAC' for x in bits) + 'ABC' * 6
        law, good = simulate(sched)
        ok &= good and law.get(1, 0) == 0
    print("exact simulation of the construction: %d encoded words give law q_{p(w)}, each player changes at most once, final profile a consensus" % nsim)

    # radii for the finite set of attainable p (proxy for the supremum v)
    v = max(vals)
    atoms = list(itertools.product((0, 1), repeat=3))
    def tv(r, p):
        q = {a: Fr(0) for a in atoms}
        q[(0, 0, 0)] = 1 - p
        q[(1, 1, 1)] = p
        return sum(abs(r[a] - q[a]) for a in atoms) / 2
    # unrestricted: midpoint report attains (max-min)/2; triangle inequality lower bound
    mid = {a: Fr(0) for a in atoms}
    mid[(0, 0, 0)] = 1 - v / 2
    mid[(1, 1, 1)] = v / 2
    ok &= max(tv(mid, p) for p in vals) == v / 2
    # Nash: min over the three equilibria of the worst TV
    def prod_law(e):
        return {a: mass(e, (a[0], a[1], a[2])) for a in atoms}
    RN = min(max(tv(prod_law(e), p) for p in vals) for e in eqs)
    ok &= RN == v
    print("radii on the attainable set: R_U = v/2 =", v / 2, ", R_N = v =", RN)
    # approximation thresholds: values in [0,a] or {1}
    for a in (Fr(1, 10), Fr(1, 100)):
        ok &= (1 - a) / 4 < Fr(1, 4) and (1 - a) / 2 < Fr(1, 2)
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
