# Programs

Each program runs from the repository root with `python3 -I -B code/<folder>/<name>.py`, prints what it checks and ends with `RESULT: PASS`. Its saved output is `code/outputs/<name>.txt`. Statement, section and equation numbers are those of the paper (version 1.0). Packages: see `requirements.txt` (z3-solver for exact decisions in rational arithmetic, sympy for one symbolic expansion, numpy and scipy for the floating-point equilibrium solver and a few linear programs); everything else is the Python 3 standard library. Random instances use fixed seeds. Run times were measured on a laptop. `bash replay.sh` runs all of them. The programs of Theorems 29 and 30 write A and B for the two players that Sections 33 to 38 of the paper call X and Y.

The programs check computed statements and test the theorems on examples and on small instances; the proofs are in the paper. No program can certify an asymptotic statement, a complexity statement or an undecidability statement; for those the programs check the constructions on small cases.

## known_order

Known order of moves (Sections 1 to 15).

- `known_order/opening_game.py`: The two-player stress test of Section 1 (the table 1/2, 8/9, 1; the cycle and the augmented loss 2/3; a randomized pure draw) and Proposition 2 (R_U = 1 - 1/M; the bound 2^-s on random product laws). Exact rational arithmetic. About 5 seconds or less.
- `known_order/network_and_records.py`: The network of Section 4 built with the weights and thresholds of the text; Lemma 3 (limits y(x), strictness, what each record through round h <= T reveals, exactly 2^m pure equilibria on two instances); the concrete partial history of Section 5 (0, 0, 1, 1; four limits); Proposition 1 on 300 random threshold networks (potential, time bound, isotone terminal map, the box test). Exact. About 35 seconds.
- `known_order/budgets_and_designs.py`: Theorem 4 on the path example ("Comparing signals" and the table of Section 7: 15/16, 7/8, 3/4, 63/64, 127/128, 0), the vertex-cover form of Section 7 on 200 random graphs, Proposition 5 on 60 random formulas (1 + #SAT limits), Theorem 8 on all 14 graphs with 2 to 4 vertices (adaptive budget = vertex cover number, exact game-tree search with z3; fixed designs with edge probes, formula (1) in floating point), Theorem 9 (the attainment inequality, exact, and the example 2^-32 against 2^-28). Needs z3-solver, numpy and scipy. About 2 minutes.
- `known_order/late_readings.py`: Section 8, the criterion of Theorem 6 and the first step of the proof of Theorem 8, exhaustively: every labelled graph on 1 to 4 sites (75 graphs), every set of direct and edge readings (11,894 probe sets), every feasible transcript (101,793): the cell is the set of independent sets of the read zero projects; positive Nash coverage decided exactly by z3 agrees with the criterion; a probe set covers all transcripts iff it covers the all-zero transcript. Needs z3-solver. About 25 seconds.
- `known_order/early_nash_values.py`: The Nash part of Theorem 4 against an independent equilibrium solver (`nash_solver.py`, a helper module, floating point, relative tolerance 1e-6): on four networks, for every hidden set and every branch of direct readings, the guaranteed mass on the all-ones branch and on the worst branch is 2^-g_N(I). Needs numpy and scipy. About 1.5 minutes.
- `known_order/nash_values.py`: Theorems 6, 7 and 11 against the same solver: formula (1) on nine cells, the K4 example of Theorem 7 exactly (5/18, 11/32, (15/128)^3, (1919/16200)^2 (1859/16200)), and the seven-player network of Theorem 11 (1/32). Needs numpy and scipy. About 5 seconds.
- `known_order/tolerance.py`: Theorem 10: the three thresholds B, U_0 and C decided exactly by z3 on 11 graphs (all-ones lower bound = fixed-design upper bound = formula), the reports of the proof checked exactly, and the formula 1 - 2^-g for kappa >= C at every budget. Needs z3-solver. About 55 seconds.
- `known_order/continuity_and_noise.py`: Theorem 12 (the equilibrium set, (1/2 - a)^n, the clipped rule and its regret c(1 + 1/K)/16, the lower bound on 200 random Lipschitz reports in floating point) and Section 15 (noisy readings 1 - prod(1 - eps_i); logit revisions: rho^(k-1)/2, the Gibbs law, the joint limit e^-lambda/2). Exact except where stated. About 35 seconds.

## hidden_order

Hidden order of moves (Sections 16 to 19).

- `hidden_order/fair_order_test.py`: Proposition 13: the two-pass extremal test against the reachable sinks on 3000 random networks with ties (150,800 profile tests). Exact. About 1.5 minutes.
- `hidden_order/sat_reduction.py`: Theorem 14: the clock-and-label gadget explored over all fair schedules on five formulas (one unsatisfiable): reachable success sets = jointly satisfiable label sets, the one-sweep order of the proof, the all-success sink; the odd-majority conversion (degrees up to 15) and one converted graph (simple, bipartite, odd degrees). Exact. About 15 seconds.
- `hidden_order/counting_digits.py`: Theorem 15: the label construction, the digit extraction without carries, the copies, the negative control (3 instead of 2), on 120 random instances and on a deterministic family of 232 (formula, visible set) pairs. Exact integer arithmetic. About 5 seconds.
- `hidden_order/long_path.py`: Theorem 16: the exact shortest improving path r(2m + 1) + 13m in the core gadget for (r, m) = (1, 1), (2, 1), (3, 1), (1, 2), (2, 2), by breadth-first search over all profiles (up to 2^26 states); the target is a sink and the core is bipartite. Exact. About 1.5 minutes.

## deadline

Observation under a deadline (Sections 20 to 24).

- `deadline/deadline_formula.py`: Theorem 18 and Section 22: the binomial lemmas (signs, thresholds h_s, Pascal, the two-step identity) and formula (2) against an exact adaptive recursion on the abstract record model for every m <= 10 (945 cases); M_2m = 2^r. Exact. About 5 seconds or less.
- `deadline/time_stamped_records.py`: Theorem 18 on actual time-stamped records built from the first-call times of B-bounded schedules: formula (2) for adaptive and fixed purchases (m <= 3, every t <= B), also with projects present (restricted adversary, see the header). Exact game-tree search. About 2 minutes.
- `deadline/coverage_records.py`: Theorem 19 on the same time-stamped records: the least adaptive and fixed budgets for positive Nash coverage on three small graphs (tau(H) for r = 0, formula (3) and nu(H) for r = 1, none for r = 2). Exact game-tree search. About 1.5 minutes.
- `deadline/covering_words.py`: Theorems 18 and 19 by direct simulation of the threshold network on every covering word of the first window, repeated periodically (63,444 scheduled paths on four short instances): every path settles at the limit of Lemma 17; formula (2) for adaptive and fixed purchases at every t; the least budgets for positive Nash coverage on one edge. Exact. About 20 seconds.
- `deadline/nash_threshold.py`: Theorem 19 and Proposition 20 on the abstract record model at r = 1: the least adaptive budget = formula (3) on all 1094 labelled graphs with up to 5 sites and an edge and on random graphs with 6 and 7 sites; fixed budget = nu(H); the disjoint stars (2s + d - 1 against s(d + 1)) and the table of Section 24; r = 0 gives tau(H). Exact. About 30 seconds.

## symmetry

Symmetry and weighted projects (Section 26).

- `symmetry/weighted_unanimity.py`: Theorem 22: the positive-coverage test for one weighted unanimity project with 2 or 3 sites, exhaustively over weights in {1, 2, 3}, a grid of slacks and every family of terminal vectors; agreement with the unweighted test iff all weights equal 2 delta. Exact. About 20 seconds.

## revision_rates

Revision rates (Sections 27 to 31).

- `revision_rates/races.py`: Theorem 23 on all 780 rate rectangles with m <= 4 pairs and endpoints in {0, 1/8, 1/4, 3/8, 1/2} and on 205 random rectangles (brute force over all Nash reports and corners = max_j H_j; some optimum mixes at least ceil(m/3) pairs; the unrestricted value, also by a floating-point linear program; sharpness), and the two checks of Section 31 (3/64, 19/64, 15/64, 3/8, 45/64; the seven-pair rectangle with H_6 < H_5 < H_7). Exact except the linear program. Needs numpy and scipy. About 1.5 minutes.
- `revision_rates/vertex_cover_probability.py`: Theorem 24 (min{C(e), c_*} <= 1 - R_N <= C(e) on six hypergraphs; equality when C(e) <= c_*; all 75 labelled graphs with up to four sites at the endpoint 1/65536; the expansion n_tau eps^tau and the star formula, with sympy) and Proposition 26 (the clipped product formula equals the directly computed overlap of the corresponding equilibria; the AM-GM step). Exact; the maximum over the project probabilities is taken on a grid, a lower estimate. Needs sympy. About 35 seconds.
- `revision_rates/time_dependent_risk.py`: Proposition 25: fair races 2^-ceil(l/2), one unresolved site max(p, 1 - p), the bound 2 sum s_i s_j on 2000 random cases, and the unrestricted formula against a floating-point linear program. Needs numpy and scipy. About 5 seconds.

## learning

Learning rules and computability (Sections 31 to 39).

- `learning/logit_limits.py`: Theorem 27 in double precision: invariance of the Gibbs law, the contraction bound (1 - (2 s_beta)^N)^floor(t/B) on every B-bounded word (B = 3, 4; t <= 11) and the coupling bound t exp(-beta g). About 1.5 minutes.
- `learning/finite_state_learners.py`: Theorem 28 (the strongly connected component criterion against an enumeration of ultimately periodic fair schedules on 400 random deterministic systems) and the paragraph on specified Markov revision laws (exact periodic limits on 300 random rational kernels against floating-point powers). About 1.5 minutes.
- `learning/safety_test.py`: Theorem 29: the decision procedure of the text (safe supports, selected lasso continuations, row bases, the homogeneous test) on 250 random instances that satisfy the promise, against direct enumeration of ultimately periodic schedules; the remark on round-robin tails (the ABA learner); the example of Section 38 (survival at least 1/4 on AB A^2B A^3B ...); the identity of Section 39.4. Exact except the floating-point check of the eventual-law matrix. About 40 seconds.
- `learning/bounded_delay.py`: Theorem 30: the three Nash equilibria of the star game, the periodicity at B = 3, the ABC/ABAC coding at B = 4, an exact simulation of the construction with a small probabilistic automaton (one change per player, law q_p(w)), and the radii v/2 and v. Exact. The undecidability input (Rote 2024) is not checked by a program. About 5 seconds or less.
- `learning/amplification.py`: The gap amplification of Section 35 (the cut 1/7 to 1/2, acceptance at most a, the ratio ((1 - a)/a)((1 - p)/p)^k, repetition) and the arithmetic of Theorem 31 (survival products, the pairs (0, 0) and (1/2, 1)). Exact. About 5 seconds or less.
- `learning/regret.py`: Proposition 32: joint play of the two monitored procedures; against all 2^12 opponent sequences, regret at most 2 before the first failed check and every epoch of the multiplicative-weights fallback within ln2/eta + l eta/2; the sum of the epoch bounds is at most 6 sqrt(T + 1). Exact. About 1 minute.

`known_order/nash_solver.py` is a helper module used by `early_nash_values.py`, `nash_values.py` and `budgets_and_designs.py`; it is not run on its own.
