#!/usr/bin/env bash
# Run every program from the repository root and compare its last line with RESULT: PASS.
# About 21 minutes in all on a laptop.
cd "$(dirname "$0")" || exit 1
status=0
for f in \
    code/known_order/opening_game.py \
    code/known_order/network_and_records.py \
    code/known_order/budgets_and_designs.py \
    code/known_order/late_readings.py \
    code/known_order/early_nash_values.py \
    code/known_order/nash_values.py \
    code/known_order/tolerance.py \
    code/known_order/continuity_and_noise.py \
    code/hidden_order/fair_order_test.py \
    code/hidden_order/sat_reduction.py \
    code/hidden_order/counting_digits.py \
    code/hidden_order/long_path.py \
    code/deadline/deadline_formula.py \
    code/deadline/time_stamped_records.py \
    code/deadline/coverage_records.py \
    code/deadline/covering_words.py \
    code/deadline/nash_threshold.py \
    code/symmetry/weighted_unanimity.py \
    code/revision_rates/races.py \
    code/revision_rates/vertex_cover_probability.py \
    code/revision_rates/time_dependent_risk.py \
    code/learning/logit_limits.py \
    code/learning/finite_state_learners.py \
    code/learning/safety_test.py \
    code/learning/bounded_delay.py \
    code/learning/amplification.py \
    code/learning/regret.py; do
    last=$(python3 -I -B "$f" | tail -1)
    echo "$f: $last"
    [ "$last" = "RESULT: PASS" ] || status=1
done
exit $status
