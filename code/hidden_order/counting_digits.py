"""Theorem 15 (counting and prediction), Section 18: the label construction and the digits.

Labels are clauses over the 2n complementary inputs z_v, zbar_v. Mandatory: (z_v or
zbar_v) and (not z_v or not zbar_v) for every variable, a SECOND copy of the negative pair
clause for every visible variable, and the original clauses (positive over inputs).
Optional: the two positive unit labels (z_v), (zbar_v) for every visible variable.
c_j = number of jointly satisfiable label subsets of size j (one input vector satisfies
all their labels). Checks, on 120 random instances (fixed seed), exact integer arithmetic:
  * c_{M+p} = the number of visible assignments that have a satisfying extension, and no
    jointly satisfiable subset is larger than M + p;
  * c_j < b = 2^(L+1) - 1 for all j, so Z = sum_j c_j b^j has the base-b digit c_{M+p} at
    position M + p (no carries), and R_U = 1 - 1/Z;
  * with q copies per label the number of jointly satisfiable copy subsets is
    sum_j c_j (2^q - 1)^j (brute force for q = 2 on three small instances);
  * the negative control: with a single negative copy, one visible variable and no clause,
    the count at size M + p is 3 instead of 2;
  * a deterministic family of 232 (formula, visible set) pairs: every formula with at most
    two clauses (repetition allowed) over one or two variables, a clause being a nonempty set
    of signed literals with at most one literal per variable, and the five formulas over three
    variables (x1 v x2 v x3); (x1 v ~x2 v x3)(x2 v ~x3); (x1 v x2 v x3)(~x1)(~x2)(~x3);
    (x1 v ~x1)(~x2 v ~x3); (x1 v x2)(~x1 v ~x2)(x2 v x3); each with every set of visible
    variables. With q = L + 1 copies per label the base-b digit at position M + p equals the
    projected count, with c_j computed by inclusion-exclusion over the label sets satisfied by
    single input vectors (and by direct enumeration where there are at most 16 labels).
Standard library only.

Run from the repository root:  python3 -I -B code/hidden_order/counting_digits.py
"""
import itertools
import random

ok = True


def build(nvars, visible, clauses, second_copy=True):
    labs = []
    for v in range(nvars):
        labs.append(("+", frozenset({2 * v, 2 * v + 1})))
        labs.append(("-", frozenset({2 * v, 2 * v + 1})))
    if second_copy:
        for v in visible:
            labs.append(("-", frozenset({2 * v, 2 * v + 1})))
    for cl in clauses:
        labs.append(("+", frozenset(2 * (abs(l) - 1) + (0 if l > 0 else 1) for l in cl)))
    M = len(labs)
    for v in visible:
        labs.append(("+", frozenset({2 * v})))
        labs.append(("+", frozenset({2 * v + 1})))
    return labs, M


def sat_masks(labs, nin):
    masks = set()
    for u in itertools.product((0, 1), repeat=nin):
        mk = 0
        for j, (s, I) in enumerate(labs):
            if (s == "+" and any(u[i] for i in I)) or (s == "-" and any(not u[i] for i in I)):
                mk |= 1 << j
        masks.add(mk)
    return masks


def counts(labs, nin):
    masks = sat_masks(labs, nin)
    fam = set()
    for mk in masks:
        bits = [j for j in range(len(labs)) if mk >> j & 1]
        for k in range(len(bits) + 1):
            for S in itertools.combinations(bits, k):
                fam.add(S)
    L = len(labs)
    c = [0] * (L + 1)
    for S in fam:
        c[len(S)] += 1
    return c


def projected_count(nvars, visible, clauses):
    vis = set()
    for a in itertools.product((0, 1), repeat=nvars):
        if all(any((a[abs(l) - 1] == 1) == (l > 0) for l in cl) for cl in clauses):
            vis.add(tuple(a[v] for v in visible))
    return len(vis)


rng = random.Random(15)
ncase = 0
for trial in range(120):
    nvars = rng.randint(1, 3)
    p = rng.randint(1, nvars)
    visible = list(range(p))
    clauses = []
    for _ in range(rng.randint(0, 3)):
        size = rng.randint(1, 3)
        vs = rng.sample(range(1, nvars + 1), min(size, nvars))
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])
    labs, M = build(nvars, visible, clauses)
    L = len(labs)
    c = counts(labs, 2 * nvars)
    target = projected_count(nvars, visible, clauses)
    b = 2 ** (L + 1) - 1
    Z = sum(c[j] * b ** j for j in range(L + 1))
    digit = (Z // b ** (M + p)) % b
    good = c[M + p] == target and all(c[j] == 0 for j in range(M + p + 1, L + 1))
    good &= all(cj < b for cj in c) and digit == target
    ncase += 1
    if not good:
        ok = False
        print("FAIL", nvars, visible, clauses, c, target)
print("random projected-counting instances: %d" % ncase, "ok" if ok else "FAIL")

# copies: q = 2 on tiny instances
for (nvars, visible, clauses) in [(1, [0], []), (1, [0], [[1]]), (2, [0], [[1, -2]])]:
    labs, M = build(nvars, visible, clauses)
    c = counts(labs, 2 * nvars)
    copies = [lab for lab in labs for _ in range(2)]
    cc = counts(copies, 2 * nvars)
    good = sum(cc) == sum(c[j] * 3 ** j for j in range(len(c)))
    ok &= good
    print("copies q=2 on %s: %d copy subsets = sum c_j 3^j %s" % ((nvars, visible, clauses), sum(cc), "ok" if good else "FAIL"))

# negative control
labs, M = build(1, [0], [], second_copy=False)
c = counts(labs, 2)
good = c[M + 1] == 3
labs_two, M_two = build(1, [0], [], second_copy=True)
c2 = counts(labs_two, 2)
good &= c2[M_two + 1] == 2
ok &= good
print("negative control: single negative copy gives %d at size M+p, two copies give %d %s" % (c[M + 1], c2[M_two + 1], "ok" if good else "FAIL"))

# ---------------- a deterministic family of 232 (formula, visible set) pairs ----------------
# Every formula with at most two clauses (repetition allowed) over one or two variables, where
# a clause is a nonempty set of signed literals with at most one literal per variable, and the
# five formulas over three variables listed below; each with every set of visible variables.
# c_j is computed by inclusion-exclusion over the label sets satisfied by single input vectors
# (subsets of size j of the union of their down-sets), and checked against the direct
# enumeration of subsets (counts) when there are at most 16 labels.
def ie_counts(labs, nin):
    masks = set()
    for u in itertools.product((0, 1), repeat=nin):
        mk = 0
        for j, (s, I) in enumerate(labs):
            if (s == "+" and any(u[i] for i in I)) or (s == "-" and any(not u[i] for i in I)):
                mk |= 1 << j
        masks.add(mk)
    coeff = {}
    for mk in sorted(masks):
        old = list(coeff.items())
        coeff[mk] = coeff.get(mk, 0) + 1
        for sub, val in old:
            both = mk & sub
            coeff[both] = coeff.get(both, 0) - val
        coeff = {k: v for k, v in coeff.items() if v}
    L = len(labs)
    c = [0] * (L + 1)
    for mk, val in coeff.items():
        size = bin(mk).count("1")
        for j in range(size + 1):
            c[j] += val * comb(size, j)
    return c


def signed_formulas():
    for n in (1, 2):
        pool = [tuple((j + 1) * sg for j, sg in enumerate(signs) if sg)
                for signs in itertools.product((-1, 0, 1), repeat=n) if any(signs)]
        for k in range(3):
            for cls in itertools.combinations_with_replacement(pool, k):
                yield n, [list(c) for c in cls]
    for cls in [((1, 2, 3),), ((1, -2, 3), (2, -3)), ((1, 2, 3), (-1,), (-2,), (-3,)),
                ((1, -1), (-2, -3)), ((1, 2), (-1, -2), (2, 3))]:
        yield 3, [list(c) for c in cls]


from math import comb
npairs = nbrute = 0
good = True
for nvars, clauses in signed_formulas():
    for p in range(nvars + 1):
        for vis in itertools.combinations(range(nvars), p):
            visible = list(vis)
            labs, M = build(nvars, visible, clauses)
            L = len(labs)
            c = ie_counts(labs, 2 * nvars)
            if L <= 16:
                nbrute += 1
                good &= c == counts(labs, 2 * nvars)
            target = projected_count(nvars, visible, clauses)
            q = L + 1
            b = 2 ** q - 1
            Z = sum(c[j] * b ** j for j in range(L + 1))
            digit = (Z // b ** (M + p)) % b
            good &= (c[M + p] == target and digit == target and all(cj < b for cj in c)
                     and all(c[j] == 0 for j in range(M + p + 1, L + 1)))
            npairs += 1
ok &= good
print("deterministic family: %d (formula, visible set) pairs, digit at position M + p = projected count with q = L + 1 copies"
      " (inclusion-exclusion counts equal the direct enumeration on %d of them) %s" % (npairs, nbrute, "ok" if good else "FAIL"))
print("RESULT: PASS" if ok else "RESULT: FAIL")
