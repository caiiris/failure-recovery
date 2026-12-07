# Evaluation of saved Qwen runs

Means give equal weight to problems. Brackets are 95% bootstrap intervals over problems.
Costs and utility are abstract points. Correctness is the fraction of all episodes that submit passing code.

## Primary comparison: POMDP minus the fixed rule selected on other folds

| Dataset | Give-up penalty | Utility difference | Six-comparison adjusted interval |
|---|---:|---:|---:|
| humanevalcomm | 0.0 | 0.00 [0.00, 0.00] | [0.00, 0.00] |
| humanevalcomm | 25.0 | 1.67 [0.86, 2.50] | [0.61, 2.81] |
| humanevalcomm | 50.0 | 0.78 [-0.07, 1.65] | [-0.33, 1.96] |
| lcb_user | 0.0 | 0.00 [0.00, 0.00] | [0.00, 0.00] |
| lcb_user | 25.0 | 0.00 [0.00, 0.00] | [0.00, 0.00] |
| lcb_user | 50.0 | 0.00 [0.00, 0.00] | [0.00, 0.00] |

## humanevalcomm, give-up penalty 0

| Policy | Correct submissions (%) | Utility | Action cost | Repairs | Fresh attempts | Asks |
|---|---:|---:|---:|---:|---:|---:|
| submit_untested | 60.7 [55.8, 65.6] | 10.73 [5.83, 15.59] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| test_only | 60.7 [55.8, 65.6] | 22.51 [18.93, 26.03] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| fixed_retry | 67.4 [62.4, 72.2] | 20.20 [15.92, 24.32] | 5.83 [5.17, 6.51] | 0.66 | 0.00 | 0.00 |
| fixed_escalation | 72.3 [67.5, 76.9] | 18.90 [14.12, 23.53] | 7.81 [6.78, 8.88] | 0.61 | 0.00 | 0.20 |
| always_ask | 72.7 [68.1, 77.1] | 18.90 [14.35, 23.38] | 8.18 [7.20, 9.19] | 0.55 | 0.00 | 0.28 |
| fixed_resample | 64.2 [59.3, 69.1] | 19.08 [14.95, 23.13] | 6.31 [5.63, 7.01] | 0.00 | 0.76 | 0.00 |
| one_step_voi | 60.7 [55.8, 65.6] | 22.51 [18.93, 26.03] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp | 60.7 [55.8, 65.6] | 22.51 [18.93, 26.03] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_ask | 60.7 [55.8, 65.6] | 22.51 [18.93, 26.03] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_resample | 60.7 [55.8, 65.6] | 22.51 [18.93, 26.03] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_rollback | 60.7 [55.8, 65.6] | 22.51 [18.93, 26.03] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_constant | 60.7 [55.8, 65.6] | 22.51 [18.93, 26.03] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |

## humanevalcomm, give-up penalty 25

| Policy | Correct submissions (%) | Utility | Action cost | Repairs | Fresh attempts | Asks |
|---|---:|---:|---:|---:|---:|---:|
| submit_untested | 60.7 [55.8, 65.6] | 10.73 [5.83, 15.59] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| test_only | 60.7 [55.8, 65.6] | 15.62 [11.43, 19.75] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| fixed_retry | 67.4 [62.4, 72.2] | 15.87 [11.07, 20.57] | 5.83 [5.17, 6.51] | 0.66 | 0.00 | 0.00 |
| fixed_escalation | 72.3 [67.5, 76.9] | 16.70 [11.62, 21.64] | 7.81 [6.78, 8.88] | 0.61 | 0.00 | 0.20 |
| always_ask | 72.7 [68.1, 77.1] | 16.69 [11.83, 21.48] | 8.18 [7.20, 9.19] | 0.55 | 0.00 | 0.28 |
| fixed_resample | 64.2 [59.3, 69.1] | 13.49 [8.78, 18.17] | 6.31 [5.63, 7.01] | 0.00 | 0.76 | 0.00 |
| one_step_voi | 60.7 [55.8, 65.6] | 15.62 [11.43, 19.75] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp | 71.6 [66.8, 76.3] | 17.80 [12.96, 22.47] | 7.18 [6.27, 8.11] | 0.48 | 0.00 | 0.20 |
| pomdp_no_ask | 65.8 [60.8, 70.7] | 17.23 [12.73, 21.62] | 3.69 [3.43, 3.94] | 0.28 | 0.00 | 0.00 |
| pomdp_no_resample | 71.6 [66.8, 76.3] | 17.80 [12.96, 22.47] | 7.18 [6.27, 8.11] | 0.48 | 0.00 | 0.20 |
| pomdp_no_rollback | 71.6 [66.8, 76.3] | 17.80 [12.96, 22.47] | 7.18 [6.27, 8.11] | 0.48 | 0.00 | 0.20 |
| pomdp_constant | 63.6 [58.7, 68.4] | 14.68 [10.12, 19.12] | 4.77 [4.08, 5.51] | 0.34 | 0.00 | 0.07 |

## humanevalcomm, give-up penalty 50

| Policy | Correct submissions (%) | Utility | Action cost | Repairs | Fresh attempts | Asks |
|---|---:|---:|---:|---:|---:|---:|
| submit_untested | 60.7 [55.8, 65.6] | 10.73 [5.83, 15.59] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| test_only | 60.7 [55.8, 65.6] | 8.73 [3.83, 13.59] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| fixed_retry | 67.4 [62.4, 72.2] | 11.55 [6.10, 16.86] | 5.83 [5.17, 6.51] | 0.66 | 0.00 | 0.00 |
| fixed_escalation | 72.3 [67.5, 76.9] | 14.49 [8.99, 19.83] | 7.81 [6.78, 8.88] | 0.61 | 0.00 | 0.20 |
| always_ask | 72.7 [68.1, 77.1] | 14.48 [9.27, 19.61] | 8.18 [7.20, 9.19] | 0.55 | 0.00 | 0.28 |
| fixed_resample | 64.2 [59.3, 69.1] | 7.90 [2.45, 13.29] | 6.31 [5.63, 7.01] | 0.00 | 0.76 | 0.00 |
| one_step_voi | 71.4 [66.8, 75.9] | 15.06 [10.03, 19.97] | 6.34 [5.68, 7.00] | 0.28 | 0.01 | 0.28 |
| pomdp | 71.6 [66.8, 76.3] | 14.73 [9.35, 19.92] | 6.91 [6.05, 7.78] | 0.49 | 0.01 | 0.20 |
| pomdp_no_ask | 67.0 [62.1, 71.8] | 11.27 [5.89, 16.53] | 5.72 [5.09, 6.36] | 0.46 | 0.21 | 0.00 |
| pomdp_no_resample | 71.6 [66.8, 76.3] | 14.76 [9.39, 19.95] | 6.87 [6.02, 7.74] | 0.49 | 0.00 | 0.20 |
| pomdp_no_rollback | 71.6 [66.8, 76.3] | 14.73 [9.35, 19.92] | 6.91 [6.05, 7.78] | 0.49 | 0.01 | 0.20 |
| pomdp_constant | 71.7 [67.0, 76.3] | 12.76 [7.42, 18.05] | 8.91 [7.84, 10.00] | 0.66 | 0.03 | 0.27 |

## lcb_user, give-up penalty 0

| Policy | Correct submissions (%) | Utility | Action cost | Repairs | Fresh attempts | Asks |
|---|---:|---:|---:|---:|---:|---:|
| submit_untested | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| test_only | 36.7 [31.3, 42.3] | 9.51 [5.74, 13.28] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| fixed_retry | 41.0 [35.5, 46.5] | 0.78 [-3.80, 5.36] | 9.97 [9.03, 10.93] | 1.35 | 0.00 | 0.00 |
| fixed_escalation | 41.1 [35.6, 46.8] | -14.24 [-20.22, -8.23] | 14.43 [12.96, 15.94] | 1.33 | 0.00 | 0.44 |
| always_ask | 41.9 [36.4, 47.4] | -13.69 [-19.69, -7.69] | 14.69 [13.27, 16.15] | 1.28 | 0.00 | 0.50 |
| fixed_resample | 42.0 [36.4, 47.8] | 0.95 [-3.67, 5.60] | 10.56 [9.54, 11.58] | 0.00 | 1.36 | 0.00 |
| one_step_voi | 36.7 [31.3, 42.3] | 9.51 [5.74, 13.28] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp | 36.7 [31.3, 42.3] | 9.51 [5.74, 13.28] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_ask | 36.7 [31.3, 42.3] | 9.51 [5.74, 13.28] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_resample | 36.7 [31.3, 42.3] | 9.51 [5.74, 13.28] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_rollback | 36.7 [31.3, 42.3] | 9.51 [5.74, 13.28] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_constant | 35.2 [29.8, 40.8] | 8.53 [4.86, 12.17] | 2.60 [2.40, 2.80] | 0.11 | 0.00 | 0.00 |

## lcb_user, give-up penalty 25

| Policy | Correct submissions (%) | Utility | Action cost | Repairs | Fresh attempts | Asks |
|---|---:|---:|---:|---:|---:|---:|
| submit_untested | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| test_only | 36.7 [31.3, 42.3] | -2.88 [-7.35, 1.68] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| fixed_retry | 41.0 [35.5, 46.5] | -9.09 [-14.42, -3.81] | 9.97 [9.03, 10.93] | 1.35 | 0.00 | 0.00 |
| fixed_escalation | 41.1 [35.6, 46.8] | -18.77 [-25.11, -12.40] | 14.43 [12.96, 15.94] | 1.33 | 0.00 | 0.44 |
| always_ask | 41.9 [36.4, 47.4] | -18.25 [-24.47, -11.95] | 14.69 [13.27, 16.15] | 1.28 | 0.00 | 0.50 |
| fixed_resample | 42.0 [36.4, 47.8] | -8.80 [-14.26, -3.30] | 10.56 [9.54, 11.58] | 0.00 | 1.36 | 0.00 |
| one_step_voi | 36.7 [31.3, 42.3] | -2.88 [-7.35, 1.68] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp | 36.7 [31.3, 42.3] | -2.88 [-7.35, 1.68] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_ask | 36.7 [31.3, 42.3] | -2.88 [-7.35, 1.68] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_resample | 36.7 [31.3, 42.3] | -2.88 [-7.35, 1.68] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_rollback | 36.7 [31.3, 42.3] | -2.88 [-7.35, 1.68] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| pomdp_constant | 36.7 [31.3, 42.3] | -2.88 [-7.35, 1.68] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |

## lcb_user, give-up penalty 50

| Policy | Correct submissions (%) | Utility | Action cost | Repairs | Fresh attempts | Asks |
|---|---:|---:|---:|---:|---:|---:|
| submit_untested | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| test_only | 36.7 [31.3, 42.3] | -15.27 [-20.68, -9.74] | 2.00 [2.00, 2.00] | 0.00 | 0.00 | 0.00 |
| fixed_retry | 41.0 [35.5, 46.5] | -18.97 [-25.27, -12.62] | 9.97 [9.03, 10.93] | 1.35 | 0.00 | 0.00 |
| fixed_escalation | 41.1 [35.6, 46.8] | -23.30 [-30.12, -16.48] | 14.43 [12.96, 15.94] | 1.33 | 0.00 | 0.44 |
| always_ask | 41.9 [36.4, 47.4] | -22.81 [-29.46, -16.08] | 14.69 [13.27, 16.15] | 1.28 | 0.00 | 0.50 |
| fixed_resample | 42.0 [36.4, 47.8] | -18.54 [-25.05, -12.05] | 10.56 [9.54, 11.58] | 0.00 | 1.36 | 0.00 |
| one_step_voi | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| pomdp | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_ask | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_resample | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| pomdp_no_rollback | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |
| pomdp_constant | 36.7 [31.3, 42.3] | -13.27 [-18.68, -7.74] | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 |

## Interpretation limits

- These are completed Qwen runs; helpers here make no model calls.
- Correctness means passing the recorded public and withheld grading tests.
- Action costs and utility are abstract points, not measured dollars or human time.
- The first generation is free in the common scoring convention.
- A problem is the sampling unit; variants and repeats are not independent problems.
- Intervals condition on the recorded folds and fitted models; they do not refit models.
- The best fixed rule is selected on other folds and held fixed during bootstrapping.
- Human assistance comes from a model acting as a user, not a human study.
- Raw R5 tapes are absent here; code-level regrading and new-policy replay are unavailable.
- R5 used the Modal subprocess harness, not the original restricted Docker backend.
- LiveCodeBench includes older problems; report its post-release stratum separately.
