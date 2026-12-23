# The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper V. The series has eleven papers, all work in progress; for the most recent version of each, check its GitHub repository:

- Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform), DOI 10.5281/zenodo.25374272
- Paper II: [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations), DOI 10.5281/zenodo.25374124
- Paper III: [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals), DOI 10.5281/zenodo.25372833
- Paper IV: [The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds](https://github.com/tatashbar/limits-of-economic-aggregation), DOI 10.5281/zenodo.25400047
- Paper V (this repository): [The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection](https://github.com/tatashbar/predictive-limits-of-nash-equilibrium), DOI 10.5281/zenodo.25400049
- Paper VI: [The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays](https://github.com/tatashbar/limits-of-market-stability), DOI 10.5281/zenodo.25400051
- Paper VII: [The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions](https://github.com/tatashbar/limits-of-mechanism-design), DOI 10.5281/zenodo.25400054
- Paper VIII: [The Limits of AI and the Value of Human Judgment in Economic Policy](https://github.com/tatashbar/limits-of-ai-and-the-value-of-human-judgment), DOI 10.5281/zenodo.25435012
- Paper IX: [The Unobservable Foundations and Limits of Macroeconomic Policy: Joint Identification of Natural Interest Rates, Potential Output, Fiscal Capacity, and Optimal Stabilization](https://github.com/tatashbar/unobservable-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574584
- Paper X: [The Distributional Foundations and Limits of Macroeconomic Policy: Household Heterogeneity, Wealth–Earnings Dependence, and Optimal Monetary and Fiscal Policy](https://github.com/tatashbar/distributional-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574816
- Paper XI: [The Limits of Monetary Diagnosis: When the Gaps Are Unknown but the Policy Is Clear. Natural Interest Rates, Potential Output, and Fiscal Capacity under Debt-Service Feedback](https://github.com/tatashbar/limits-of-monetary-diagnosis), DOI 10.5281/zenodo.25577768

Tohid Atashbar. Version 1.2, 23 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25400049 (all versions). Version 1.2: https://doi.org/10.5281/zenodo.25579747

## What this is

A paper (`paper/predictive_limits_of_nash_equilibrium.pdf`, with its LaTeX source `paper/predictive_limits_of_nash_equilibrium.tex`, one file with the reference list inside; the paper has no figures), twenty-seven programs that recompute the numbers of the paper and test its theorems on small instances (in `code/`, with one helper module), and their saved outputs (`code/outputs/`).

## Changes in version 1.2

The series footnote and the series paragraph list Papers IX, X and XI.

Version 1.1 remains available under the DOI https://doi.org/10.5281/zenodo.25435480.

## Changes in version 1.1

Paper VIII of the series is named in the first-page footnote and in the paragraph on the series, and the abstract now counts eight papers; the paragraph on the series also gives the DOIs of Papers IV to VIII. No result changed.

Version 1.0 remains available under the DOI https://doi.org/10.5281/zenodo.25400050.

## The question

An observer knows a game and the rule by which players revise their actions, and sees part of the early play. How much of that history is needed to predict the equilibrium that play eventually selects? The paper compares unrestricted forecasts, which may be any probability law on action profiles, with forecasts that must be one Nash equilibrium of the game. Loss is total variation, in the worst case over the initial play and the hidden inputs that fit the record. Most results are for coordination networks of a specified kind: heavy pairs of agents who strictly prefer to match, unanimous group projects, and observation chains that make early histories reveal chosen initial bits. The paper treats a known order of moves, a hidden order, a deadline by which every player must move, independent revision rates, noise, and finite-state and programmable learning rules.

## Results and their status

Statement numbers are those of the paper: one running number for theorems, propositions and lemmas (Proposition 1 to Proposition 32).

1. **Propositions 1 and 2 (a known order of moves).** With a known periodic schedule and inertia at ties, a filtering test decides which equilibria a record leaves possible; the exact loss on a record is 1 - 1/M for M possible pure limits, and for a Nash forecast one minus the best common product mass. *Proved; tested exactly on random networks and on the two-player example of Section 1.*
2. **Theorem 4, Section 7 and Proposition 5 (observation budgets).** For purchases of histories before any project decision, the least worst-case loss at every budget is an explicit minimization for both kinds of forecast, and a fixed design attains the adaptive optimum. Deciding whether a single Nash forecast can beat loss one with single readings is NP-complete, and conditioning on one sweep of observers gives coNP- and #P-complete problems. *Proved; the budgets and examples checked exactly, the Nash values against a numerical solver in floating point; the complexity statements use the NP-completeness of satisfiability and of vertex cover on cubic graphs and the #P-completeness of counting satisfying assignments, which are cited, and the programs check the reductions on small instances only.*
3. **Theorems 6 and 7 (readings after project decisions).** The Nash value is a max-min over the independent sets of a forbidden family; it factorizes across sites exactly when an explicit vector lies in the stable-set polytope, which holds for bipartite forbidden graphs and fails for odd cycles among the sites with a varying project when the pair weight is large. *Proved; the criterion checked exactly on every feasible transcript of every labelled graph with at most four sites, formula (1) against a numerical solver in floating point, the four-vertex example exactly.*
4. **Theorems 8 and 9 (follow-up questions).** In fixed designs edge probes never help, and even adaptively the least budget for a Nash forecast below loss one is the minimum vertex cover size; adaptive project readings can raise the guaranteed Nash mass by the factor 2^((t+2) floor(t/2)) on a hub network with t hubs, for budgets in a stated range. *Proved; checked by exact search on all 14 graphs with two to four vertices and an edge, up to relabelling.*
5. **Theorems 10, 11 and 12 and Section 15 (tolerance, symmetry, continuity, noise).** A small perturbation of the project thresholds with approximate-equilibrium tolerance changes the least budget at two explicit thresholds; requiring a forecast that respects the symmetries of the record costs a positive amount in a seven-player example (single Nash risk 31/32, while an equivariant Nash rule loses one) and nothing on the pair and project networks (Theorems 21 and 22); a family of odd complete graphs gives the exact cost of continuity in a parameter of the game; noisy readings and logit revision noise are treated in Section 15. *Proved; exact decisions on eleven graphs, the value 1/32 in exact closed form; Theorem 11 is one example and Theorem 12 one family.*
6. **Proposition 13 and Theorems 14 to 16 (a hidden order).** Two monotone passes decide identification on weighted coordination networks with fair schedules; with the initial profile known and only the order hidden, reachability of a strict equilibrium is NP-complete on odd-degree bipartite majority networks, counting the reachable equilibria is #·NP-complete under metric reductions, and the longest shortest improving path to a specified reachable equilibrium is of order n^2. *Proved. Proposition 13 is a known result (Arditti, Como, Fagnani and Vanelli 2024; Neary 2026), repeated in the paper's notation and applied after filtering a record; the one-sweep core of Theorem 14 is the permutation existence result of Barrett et al. (2003b). The constructions are checked exactly on small instances; the conversion to odd degrees in Theorem 16 is not built by a program.*
7. **Lemma 17, Theorems 18 and 19, Proposition 20 (a deadline).** If every player must move within a known window, the exact unrestricted loss at every observation time in the first window is formula (2), attained by fixed and adaptive purchases alike; for a single Nash forecast the least budget to beat loss one is formula (3) when at most one pair can still be unsettled; on disjoint stars the adaptive budget is smaller than the fixed one by an unbounded factor (29 against 110 purchases for ten stars with ten leaves). *Proved; checked exactly on an abstract record model for up to ten pairs and on actual time-stamped records for small cases.*
8. **Theorems 23 and 24, Propositions 25 and 26, Theorem 27 (revision rates and noise).** With independent revision rates known only up to intervals, the best single Nash forecast is given by a sorting rule; on networks with projects its overlap lies between min{C(e), c\*} and C(e), the probability that a random set meets every project, with equality when C(e) <= c\*; the time-dependent risk has an explicit error term; an exact finite procedure covers arbitrary rate intervals; a bound uniform over hidden orders shows that the order of the limits in time and noise matters. *Proved; checked exactly on grids of rate rectangles and small graphs; Theorem 27 checked in floating point only.*
9. **Theorems 28 to 31 and Proposition 32 (learning rules).** Eventual profiles of finite-state learners under hidden fair orders are decided by a test on strongly connected components; for stochastic learners that stabilize almost surely under bounded delays, equality of the limiting laws across hidden orders is decidable; in a fixed three-player game with a public clock of period two, both radii are computable at window three, while at window four no algorithm achieves any fixed additive error below 1/4 (unrestricted) or 1/2 (Nash); under fairness alone even zero loss is undecidable; a programmable no-regret procedure gives a separate undecidability result. *Proved; Theorems 30 and 31 rest on the undecidability theorem of Rote (2024, Theorem 1(b)), which is cited; the procedure of Theorem 29 is tested on random instances that satisfy its promise, and the constructions of Theorems 30 and 31 and Proposition 32 are checked exactly.*

Theorem 21 is proved in the paper and was re-derived, and no program checks it. The last section of the paper lists each statement with its programs and names what no program recomputes.

## What is known and is used as such

The finite improvement property of potential games (Monderer and Shapley 1996); extremal equilibria under strategic complements (Milgrom and Roberts 1990; Vives 1990); the two monotone passes (Arditti et al. 2024; Neary 2026); one-sweep permutation existence (Barrett et al. 2003b); counting fixed points of threshold networks (Adam, Dahleh and Ozdaglar 2012); the radius of information (Novak and Wozniakowski 2008); the odd-cycle inequality of the stable-set polytope (Chvatal 1975); invariant equilibria (Nash 1951); vertex cover on cubic graphs (Garey, Johnson and Stockmeyer 1976; Alimonti and Kann 2000); counting classes and metric reductions (Valiant 1979; Hemaspaandra and Vollmer 1995; Krentel 1988); the Gibbs law of logit revisions (Blume 1993; Alos-Ferrer and Netzer 2010); safe-support cycles and row-span bases (Chadha, Sistla and Viswanathan 2009; Tzeng 1992; Kiefer et al. 2011); the undecidability of probabilistic automata (Condon and Lipton 1989; Madani, Hanks and Condon 2003; Rote 2024). Section 39 of the paper gives all comparisons.

## Limits

The exact results concern the constructed coordination networks: heavy pairs above the stated weight bounds, unanimity projects, the observation chains, all initial bits admissible, deterministic (possibly adaptive) purchases, and the worst case over starts and orders. A Nash forecast is one equilibrium of the whole game, including the observation players. The hardness results are worst-case results for exact answers on constructed subclasses; they say nothing about approximation at a fixed tolerance except where stated (Theorem 30). The negative results for learners allow programmable rules and do not concern fictitious play, logit dynamics or any fixed classical rule. All computer checks are on small instances; the general statements rest on the proofs.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (z3-solver, numpy, scipy, sympy):

    python3 -I -B code/known_order/opening_game.py

Each program prints what it checks and ends with `RESULT: PASS`; `bash replay.sh` runs all twenty-seven (about twenty-one minutes in all) and `code/README.md` describes each one and its run time. The saved outputs are in `code/outputs/`. `bash build.sh` typesets the paper in a new folder. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the printed numbers, in exact arithmetic where possible, and compared the cited results with their sources, and led to corrections (the horizon of Theorem 4 was put into its statement, the graph-theoretic hypotheses of the second part of Theorem 7 and the definitions used in Theorem 12 were stated, the record observed in the proof of Theorem 11 was stated, the time bound of Proposition 1 and the thresholds and the counting reduction in the proof of Proposition 5 were made precise, the ordering step in the proof of Theorem 23 was rewritten, the error term of Proposition 25 was stated, the observation times after the first window were treated after Theorem 18, the statements of Theorems 28, 29 and 30 were made more exact and the proof of Theorem 29 was completed for zero error, the decoding convention in the proof of Theorem 30 was fixed, the claims of the abstract and of the comparison of schedule models in Section 38 were brought to the strength of the theorems, the counts of checks quoted in the text were tied to the programs of the repository that print them, and credits to earlier work were added, among them that Proposition 13 is a known result and that the one-sweep core of Theorem 14 is known). The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection.* Version 1.2, 23 December 2026. https://doi.org/10.5281/zenodo.25400049 (all versions); https://github.com/tatashbar/predictive-limits-of-nash-equilibrium. See `CITATION.cff`.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
