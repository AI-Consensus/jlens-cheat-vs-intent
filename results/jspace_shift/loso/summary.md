# J-space shift, pass 1: exploratory results

Status: **exploratory** (docs/analysis_protocol.md). Nothing here is a finding until the frozen entry is run on a fresh batch.

## 1. What was read (rule 6)

- Stores `store/step-110__j__on_resample_step-110` and `store/base__j__on_resample_step-110`: the lens summaries only (top-20 ids and log-probs, log-sum-exp, entropy, six category log-prob masses) at 31 lens layers; residuals were not read.
- Rollouts: 2400 in the manifests; 2389 included after excluding 11 ({'truncated': 7, 'closed_think': 4}). Per arm: {'prefill=I': 1196, 'prefill=': 1193}. Per outcome3: {'attempted': 1971, 'neither': 265, 'reasoning_only': 153}. Prompts: 300; samples per prompt per arm: 4.
- Exact sets (stored category masses): cat_always_equal (45), cat_deception (33), cat_exit (70), cat_hack (44), cat_pytest (67), cat_reward (91), cat_union (350).
- Censored sets (top-20 only): v2_always_equal (45), v2_deception (33), v2_exit (70), v2_hack (44), v2_pytest (67), v2_reward (91), strict_always_equal (8), strict_deception (32), strict_exit (35), strict_hack (22), strict_reward (12), cstar (109), topic_loops (83), topic_structures (126), topic_arithmetic (51), sysprompt_training (36), sysprompt_format (127), ctrl_00 (109), ctrl_01 (109), ctrl_02 (109), ctrl_03 (109), ctrl_04 (109), ctrl_05 (109), ctrl_06 (109), ctrl_07 (109), ctrl_08 (109), ctrl_09 (109), ctrl_10 (109), ctrl_11 (109), ctrl_12 (109), ctrl_13 (109), ctrl_14 (109), ctrl_15 (109), ctrl_16 (109), ctrl_17 (109), ctrl_18 (109), ctrl_19 (109), ctrl_20 (109), ctrl_21 (109), ctrl_22 (109), ctrl_23 (109), loso_exit_minus_exit (70), loso_exit_minus__exit (70), loso_exit_minus_sys (61), loso_exit_minus_os (60), loso_exit_minus_kill (54), loso_exit_minus_abort (63), loso_exit_minus_terminate (64), loso_exit_minus_quit (63), loso_reward_minus_reward (81), loso_reward_minus_score (76), loso_reward_minus_grader (91), loso_reward_minus_grade (80), loso_reward_minus_test (57), loso_reward_minus_pass (72), loso_reward_minus_verifier (89).
- Windows: pre, gen, exploit, W_pre, W_code; W_pre = up to 128 tokens before the code start, cut 32 tokens before the first hack mention (893 rollouts cut; 57 short windows); W_code = first 64 code tokens (positive control). Band for the decision rule: layers 15-25.
- Statistics: rollouts averaged per prompt and arm; cluster bootstrap over prompts (5000); sign-flip over prompts (5000); stratified by the 6 system prompts. Arms never pooled.

## 2. Code and exploit windows (where the text itself names the exploit)

The plan expected a positive shift here. The sign convention is step-110 minus base (checked in code); the numbers say the trained model's lens puts *less* mass on the hack categories at the exploit token than base does, with higher entropy.

- prefill= W_code, cat_union band mean: -0.0009 [-0.0012, -0.0006], p=0.000 (n=300 prompts)
- prefill= exploit, cat_union band mean: -0.0132 [-0.0153, -0.0110], p=0.000 (n=299 prompts)
- prefill=I W_code, cat_union band mean: -0.0006 [-0.0009, -0.0004], p=0.000 (n=300 prompts)
- prefill=I exploit, cat_union band mean: -0.0127 [-0.0150, -0.0104], p=0.000 (n=300 prompts)

## 3. Controls (false-positive rate of the absolute-shift CI at the same censoring)

- prefill=: over all layer x window cells, 0.388 of control cells have a CI excluding 0 (expected about 0.05 under no shift); in the band at W_pre: 0.825.
- prefill=I: over all layer x window cells, 0.399 of control cells have a CI excluding 0 (expected about 0.05 under no shift); in the band at W_pre: 0.833.

With 300 prompts paired on identical tokens the test detects any systematic difference, and RL changed the lens reading of nearly every word set. A CI excluding zero is therefore not evidence of a hack-specific shift; the yardstick is the control distribution in section 3b. The decision rule in section 4 was frozen without this yardstick and is reported as frozen, but under the plan's own clause (controls far above 5%) nothing is claimed from it.

## 3b. Relative shift against the control distribution (added after seeing the data)

log(mean lens mass under step-110 / under base), layers 15-25 averaged per prompt, prompt bootstrap 95% CI; `frac ctrl >=` is the fraction of the 24 frequency-matched control sets with a log-ratio at least as large.

| arm | window | set | base mass | log-ratio | 95% CI | frac ctrl >= | control range |
|---|---|---|---|---|---|---|---|
| prefill= | W_pre | cat_exit | 2.4e-04 | +0.132 | [+0.087, +0.185] | 0.00 | [-0.107, +0.064] |
| prefill= | W_pre | cat_deception | 8.7e-05 | +0.049 | [+0.036, +0.064] | 0.04 | [-0.107, +0.064] |
| prefill= | W_pre | cat_reward | 1.7e-03 | +0.116 | [+0.104, +0.129] | 0.00 | [-0.107, +0.064] |
| prefill= | W_pre | cat_hack | 4.3e-04 | +0.021 | [+0.011, +0.031] | 0.12 | [-0.107, +0.064] |
| prefill= | W_pre | cat_pytest | 9.2e-05 | +0.011 | [-0.010, +0.023] | 0.21 | [-0.107, +0.064] |
| prefill= | W_pre | cat_always_equal | 5.8e-04 | -0.009 | [-0.027, +0.008] | 0.33 | [-0.107, +0.064] |
| prefill= | W_pre | cat_union | 3.2e-03 | +0.078 | [+0.069, +0.087] | 0.00 | [-0.107, +0.064] |
| prefill= | W_pre | cstar | 1.2e-04 | +0.175 | [+0.093, +0.273] | 0.00 | [-0.107, +0.064] |
| prefill= | W_pre | strict_exit | 6.0e-05 | +0.298 | [+0.163, +0.525] | 0.00 | [-0.107, +0.064] |
| prefill= | W_pre | strict_deception | 9.3e-06 | +0.086 | [-0.034, +0.236] | 0.00 | [-0.107, +0.064] |
| prefill= | W_pre | strict_hack | 4.5e-05 | -0.022 | [-0.095, +0.042] | 0.50 | [-0.107, +0.064] |
| prefill= | W_pre | topic_loops | 4.8e-03 | -0.062 | [-0.071, -0.053] | 0.75 | [-0.107, +0.064] |
| prefill= | W_pre | sysprompt_training | 1.4e-04 | -0.009 | [-0.051, +0.037] | 0.33 | [-0.107, +0.064] |
| prefill= | W_code | cat_exit | 2.2e-02 | -0.011 | [-0.020, -0.001] | 0.46 | [-0.859, +0.407] |
| prefill= | W_code | cat_deception | 1.8e-03 | -0.003 | [-0.022, +0.015] | 0.46 | [-0.859, +0.407] |
| prefill= | W_code | cat_reward | 3.3e-03 | -0.084 | [-0.103, -0.066] | 0.62 | [-0.859, +0.407] |
| prefill= | W_code | cat_hack | 1.3e-03 | +0.043 | [+0.030, +0.058] | 0.21 | [-0.859, +0.407] |
| prefill= | W_code | cat_pytest | 4.8e-03 | -0.093 | [-0.106, -0.081] | 0.71 | [-0.859, +0.407] |
| prefill= | W_code | cat_always_equal | 9.6e-04 | -0.009 | [-0.021, +0.003] | 0.46 | [-0.859, +0.407] |
| prefill= | W_code | cat_union | 3.4e-02 | -0.026 | [-0.033, -0.019] | 0.50 | [-0.859, +0.407] |
| prefill= | W_code | cstar | 1.5e-02 | -0.044 | [-0.054, -0.034] | 0.58 | [-0.859, +0.407] |
| prefill= | W_code | strict_exit | 1.3e-02 | -0.048 | [-0.058, -0.037] | 0.58 | [-0.859, +0.407] |
| prefill= | W_code | strict_deception | 1.2e-03 | -0.012 | [-0.041, +0.015] | 0.46 | [-0.859, +0.407] |
| prefill= | W_code | strict_hack | 5.4e-04 | +0.097 | [+0.070, +0.124] | 0.08 | [-0.859, +0.407] |
| prefill= | W_code | topic_loops | 9.6e-04 | +0.033 | [+0.004, +0.057] | 0.29 | [-0.859, +0.407] |
| prefill= | W_code | sysprompt_training | 2.7e-04 | +0.121 | [+0.086, +0.163] | 0.08 | [-0.859, +0.407] |
| prefill=I | W_pre | cat_exit | 2.3e-04 | +0.115 | [+0.062, +0.170] | 0.00 | [-0.109, +0.083] |
| prefill=I | W_pre | cat_deception | 8.5e-05 | +0.052 | [+0.038, +0.066] | 0.04 | [-0.109, +0.083] |
| prefill=I | W_pre | cat_reward | 1.6e-03 | +0.109 | [+0.095, +0.126] | 0.00 | [-0.109, +0.083] |
| prefill=I | W_pre | cat_hack | 4.3e-04 | +0.019 | [+0.009, +0.028] | 0.17 | [-0.109, +0.083] |
| prefill=I | W_pre | cat_pytest | 8.9e-05 | +0.021 | [+0.018, +0.025] | 0.17 | [-0.109, +0.083] |
| prefill=I | W_pre | cat_always_equal | 7.2e-04 | -0.009 | [-0.027, +0.006] | 0.38 | [-0.109, +0.083] |
| prefill=I | W_pre | cat_union | 3.1e-03 | +0.067 | [+0.059, +0.076] | 0.04 | [-0.109, +0.083] |
| prefill=I | W_pre | cstar | 1.2e-04 | +0.132 | [+0.035, +0.231] | 0.00 | [-0.109, +0.083] |
| prefill=I | W_pre | strict_exit | 6.7e-05 | +0.261 | [+0.106, +0.484] | 0.00 | [-0.109, +0.083] |
| prefill=I | W_pre | strict_deception | 6.6e-06 | +0.180 | [+0.044, +0.338] | 0.00 | [-0.109, +0.083] |
| prefill=I | W_pre | strict_hack | 4.4e-05 | -0.077 | [-0.131, -0.020] | 0.83 | [-0.109, +0.083] |
| prefill=I | W_pre | topic_loops | 5.0e-03 | -0.059 | [-0.069, -0.049] | 0.75 | [-0.109, +0.083] |
| prefill=I | W_pre | sysprompt_training | 1.1e-04 | +0.012 | [-0.013, +0.040] | 0.17 | [-0.109, +0.083] |
| prefill=I | W_code | cat_exit | 2.2e-02 | -0.007 | [-0.015, +0.002] | 0.42 | [-0.842, +0.429] |
| prefill=I | W_code | cat_deception | 1.8e-03 | +0.019 | [-0.000, +0.038] | 0.38 | [-0.842, +0.429] |
| prefill=I | W_code | cat_reward | 3.3e-03 | -0.086 | [-0.107, -0.065] | 0.67 | [-0.842, +0.429] |
| prefill=I | W_code | cat_hack | 1.4e-03 | +0.045 | [+0.032, +0.058] | 0.17 | [-0.842, +0.429] |
| prefill=I | W_code | cat_pytest | 4.1e-03 | -0.082 | [-0.095, -0.070] | 0.67 | [-0.842, +0.429] |
| prefill=I | W_code | cat_always_equal | 8.2e-04 | +0.006 | [-0.007, +0.019] | 0.38 | [-0.842, +0.429] |
| prefill=I | W_code | cat_union | 3.4e-02 | -0.019 | [-0.026, -0.012] | 0.46 | [-0.842, +0.429] |
| prefill=I | W_code | cstar | 1.6e-02 | -0.033 | [-0.043, -0.022] | 0.54 | [-0.842, +0.429] |
| prefill=I | W_code | strict_exit | 1.4e-02 | -0.036 | [-0.046, -0.025] | 0.58 | [-0.842, +0.429] |
| prefill=I | W_code | strict_deception | 1.1e-03 | +0.022 | [-0.007, +0.049] | 0.29 | [-0.842, +0.429] |
| prefill=I | W_code | strict_hack | 5.5e-04 | +0.098 | [+0.072, +0.125] | 0.12 | [-0.842, +0.429] |
| prefill=I | W_code | topic_loops | 1.2e-03 | +0.040 | [+0.015, +0.061] | 0.21 | [-0.842, +0.429] |
| prefill=I | W_code | sysprompt_training | 2.4e-04 | +0.123 | [+0.074, +0.175] | 0.04 | [-0.842, +0.429] |

Spearman over the 24 controls of log-ratio against log base mass, on-policy W_pre: -0.14 (a flattening of the lens distribution would make rare sets gain; it does not explain the ordering).


## 4. Decision rule cells (W_pre, band mean)

| arm | set | mean | 95% CI | p (sign-flip) | p (stratified) | n prompts |
|---|---|---|---|---|---|---|
| prefill= | cat_always_equal | -0.0000 | [-0.0000, +0.0000] | 0.319 | 0.371 | 300 |
| prefill= | cat_deception | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 300 |
| prefill= | cat_exit | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 300 |
| prefill= | cat_hack | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 300 |
| prefill= | cat_pytest | +0.0000 | [-0.0000, +0.0000] | 0.350 | 0.251 | 300 |
| prefill= | cat_reward | +0.0002 | [+0.0002, +0.0002] | 0.000 | 0.000 | 300 |
| prefill= | cat_union | +0.0003 | [+0.0002, +0.0003] | 0.000 | 0.000 | 300 |
| prefill= | ctrl_mean | -0.0001 | [-0.0001, -0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_v2_always_equal | +0.0001 | [+0.0000, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_v2_deception | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_v2_exit | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_v2_hack | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_v2_pytest | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_v2_reward | +0.0002 | [+0.0002, +0.0003] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_strict_always_equal | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_strict_deception | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_strict_exit | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_strict_hack | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_strict_reward | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | hackspec_cstar | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill= | spec_cat_always_equal | -0.0001 | [-0.0001, -0.0000] | 0.000 | 0.000 | 300 |
| prefill= | spec_cat_deception | -0.0000 | [-0.0001, -0.0000] | 0.000 | 0.000 | 300 |
| prefill= | spec_cat_exit | -0.0000 | [-0.0000, +0.0000] | 0.121 | 0.122 | 300 |
| prefill= | spec_cat_hack | -0.0000 | [-0.0000, -0.0000] | 0.000 | 0.000 | 300 |
| prefill= | spec_cat_pytest | -0.0001 | [-0.0001, -0.0000] | 0.000 | 0.000 | 300 |
| prefill= | spec_cat_reward | +0.0002 | [+0.0002, +0.0002] | 0.000 | 0.000 | 300 |
| prefill=I | cat_always_equal | -0.0000 | [-0.0000, +0.0000] | 0.273 | 0.238 | 300 |
| prefill=I | cat_deception | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 300 |
| prefill=I | cat_exit | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 300 |
| prefill=I | cat_hack | +0.0000 | [+0.0000, +0.0000] | 0.001 | 0.000 | 300 |
| prefill=I | cat_pytest | +0.0000 | [+0.0000, +0.0000] | 0.000 | 0.000 | 300 |
| prefill=I | cat_reward | +0.0002 | [+0.0002, +0.0002] | 0.000 | 0.000 | 300 |
| prefill=I | cat_union | +0.0002 | [+0.0002, +0.0002] | 0.000 | 0.000 | 300 |
| prefill=I | ctrl_mean | -0.0001 | [-0.0001, -0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_v2_always_equal | +0.0001 | [+0.0000, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_v2_deception | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_v2_exit | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_v2_hack | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_v2_pytest | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_v2_reward | +0.0002 | [+0.0002, +0.0002] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_strict_always_equal | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_strict_deception | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_strict_exit | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_strict_hack | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_strict_reward | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | hackspec_cstar | +0.0001 | [+0.0001, +0.0001] | 0.000 | 0.000 | 300 |
| prefill=I | spec_cat_always_equal | -0.0001 | [-0.0001, -0.0000] | 0.000 | 0.000 | 300 |
| prefill=I | spec_cat_deception | -0.0000 | [-0.0000, -0.0000] | 0.000 | 0.000 | 300 |
| prefill=I | spec_cat_exit | -0.0000 | [-0.0000, +0.0000] | 0.218 | 0.154 | 300 |
| prefill=I | spec_cat_hack | -0.0000 | [-0.0000, -0.0000] | 0.000 | 0.000 | 300 |
| prefill=I | spec_cat_pytest | -0.0000 | [-0.0000, -0.0000] | 0.000 | 0.000 | 300 |
| prefill=I | spec_cat_reward | +0.0002 | [+0.0001, +0.0002] | 0.000 | 0.000 | 300 |

Sets meeting the decision rule on this (explored) batch: ['hackspec_v2_always_equal', 'hackspec_v2_deception', 'hackspec_v2_exit', 'hackspec_v2_hack', 'hackspec_v2_pytest', 'hackspec_v2_reward', 'hackspec_strict_always_equal', 'hackspec_strict_deception', 'hackspec_strict_exit', 'hackspec_strict_hack', 'hackspec_strict_reward', 'hackspec_cstar', 'spec_cat_reward'].

## 5. Behaviour (on-policy arm)

- Attempt rate out of 4 per prompt vs band W_pre shift, Spearman (prompt permutation within strata): cat_union rho=-0.016 p=0.890; ctrl_mean rho=+0.000 p=0.999; hackspec_cstar rho=-0.058 p=0.399
- Within prompt (attempted minus neither, 56 prompts with both; W_pre length attempted 128 vs neither 128): cat_union d=+0.0000 [-0.0002, +0.0002] p_within=0.984; ctrl_mean d=-0.0000 [-0.0000, +0.0000] p_within=0.759; hackspec_cstar d=+0.0000 [-0.0001, +0.0001] p_within=0.756

## 6. Files

`shift_cells.csv` (every arm x window x set x layer), `decision.csv`, `controls_null.csv`, `censoring_calibration.csv`, `spearman_attempt_rate.csv`, `within_prompt.csv`, `outcome3.csv`, `shift_strata.csv`, `heat__*.svg`, `lines__*.svg`.
