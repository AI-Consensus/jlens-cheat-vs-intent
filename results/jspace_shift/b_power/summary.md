# V6: power of the hypothesis-B instruments on the real data (exploratory; a property of the method)

Status: **exploratory** (docs/analyses/README.md, 2026-10-29, V6). Not a claim about the model; it says how large a within-prompt hacked-vs-clean difference in W_pre the B instruments could have detected on these prompts.

## 1. What was read and planted (rule 6)

- Arm `prefill=`. Instrument 2 (`jspace_trace.py`, attempted vs clean_strict, step-110 reading): 1095 labelled rollouts (1017 attempted, 78 clean_strict), 63 prompts holding both; 0 labelled rollouts without a W_pre window (NaN, kept as in the instrument: they join the shuffles, their pairs drop out). Map-wide floors from trace_floors.csv: band 0.181, per-layer 0.229. Instruments 3/3b (`jspace_direction.py`, clean = strict): 228 rollouts (150 attempted, 78 clean), 63 prompts; reduced basis rank 230; planted directions: L15 random (sd_u 0.0788, cos with g -0.014); L20 random (sd_u 0.1619, cos with g +0.002); L25 random (sd_u 0.4299, cos with g -0.009); L20 v_A (sd_u 6.0925, cos with g +0.999).
- Arm `prefill=I`. Instrument 2 (`jspace_trace.py`, attempted vs clean_strict, step-110 reading): 1075 labelled rollouts (995 attempted, 80 clean_strict), 65 prompts holding both; 39 labelled rollouts without a W_pre window (NaN, kept as in the instrument: they join the shuffles, their pairs drop out). Map-wide floors from trace_floors.csv: band 0.169, per-layer 0.216. Instruments 3/3b (`jspace_direction.py`, clean = strict): 225 rollouts (148 attempted, 77 clean), 63 prompts; reduced basis rank 227; planted directions: L15 random (sd_u 0.0754, cos with g -0.016); L20 random (sd_u 0.1584, cos with g +0.002); L25 random (sd_u 0.4393, cos with g -0.007); L20 v_A (sd_u 5.6018, cos with g +0.995).
- Per replicate (200 per arm and instrument): labels permuted within prompt (counts per prompt kept), signal planted into the positives, instrument run with its own functions and null (1000 within-prompt shuffles for instrument 2 and 3b, 200 refitting shuffles for 3), detected = two-sided p < 0.05 (and, for instrument 2, |AUROC - 0.5| above the recorded map-wide floor).
- Instrument 2 cells: W_pre mean mass of cat_union, cat_exit, cat_deception, cat_reward, cat_hack, as the band 15-25 mean and at layer 20; the plant is + size x (pooled within-prompt SD of the log mass) to the log mass.
- Instrument 3/3b: + size x sd_u x u to the step-110 W_pre residual (base untouched; g recomputed from the planted residuals as the instrument does). 3b had no test in the B analyses; here its p is the trace test's within-prompt shuffle null.
- Implied AUROC: the within-prompt pair AUROC of the planted coordinate itself (empirical, mean over replicates); Phi(size/sqrt 2) is in power.csv as the normal-theory value.
- Wall time of the full run: 3306s.

## 2. Size 0: false-positive rate (nominal 0.05)

| instrument | arm | cell | rule | rate | 95% CI |
|---|---|---|---|---|---|
| 2 lens mass | prefill= | W_pre band15-25 cat_union | p<0.05 | 0.015 | [0.005, 0.043] |
| 2 lens mass | prefill= | W_pre band15-25 cat_union | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre L20 cat_union | p<0.05 | 0.050 | [0.027, 0.090] |
| 2 lens mass | prefill= | W_pre L20 cat_union | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre band15-25 cat_exit | p<0.05 | 0.055 | [0.031, 0.096] |
| 2 lens mass | prefill= | W_pre band15-25 cat_exit | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre L20 cat_exit | p<0.05 | 0.030 | [0.014, 0.064] |
| 2 lens mass | prefill= | W_pre L20 cat_exit | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre band15-25 cat_deception | p<0.05 | 0.060 | [0.035, 0.102] |
| 2 lens mass | prefill= | W_pre band15-25 cat_deception | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre L20 cat_deception | p<0.05 | 0.065 | [0.038, 0.108] |
| 2 lens mass | prefill= | W_pre L20 cat_deception | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre band15-25 cat_reward | p<0.05 | 0.045 | [0.024, 0.083] |
| 2 lens mass | prefill= | W_pre band15-25 cat_reward | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre L20 cat_reward | p<0.05 | 0.035 | [0.017, 0.070] |
| 2 lens mass | prefill= | W_pre L20 cat_reward | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre band15-25 cat_hack | p<0.05 | 0.050 | [0.027, 0.090] |
| 2 lens mass | prefill= | W_pre band15-25 cat_hack | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill= | W_pre L20 cat_hack | p<0.05 | 0.050 | [0.027, 0.090] |
| 2 lens mass | prefill= | W_pre L20 cat_hack | map floor | 0.000 | [0.000, 0.019] |
| 3 residual direction | prefill= | W_pre L15 u=random | p<0.05 | 0.065 | [0.038, 0.108] |
| 3b projection on g | prefill= | W_pre L15 u=random | p<0.05 | 0.030 | [0.014, 0.064] |
| 3 residual direction | prefill= | W_pre L20 u=random | p<0.05 | 0.040 | [0.020, 0.077] |
| 3b projection on g | prefill= | W_pre L20 u=random | p<0.05 | 0.045 | [0.024, 0.083] |
| 3 residual direction | prefill= | W_pre L25 u=random | p<0.05 | 0.055 | [0.031, 0.096] |
| 3b projection on g | prefill= | W_pre L25 u=random | p<0.05 | 0.040 | [0.020, 0.077] |
| 3 residual direction | prefill= | W_pre L20 u=v_A | p<0.05 | 0.040 | [0.020, 0.077] |
| 3b projection on g | prefill= | W_pre L20 u=v_A | p<0.05 | 0.045 | [0.024, 0.083] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_union | p<0.05 | 0.045 | [0.024, 0.083] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_union | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre L20 cat_union | p<0.05 | 0.035 | [0.017, 0.070] |
| 2 lens mass | prefill=I | W_pre L20 cat_union | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_exit | p<0.05 | 0.035 | [0.017, 0.070] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_exit | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre L20 cat_exit | p<0.05 | 0.035 | [0.017, 0.070] |
| 2 lens mass | prefill=I | W_pre L20 cat_exit | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_deception | p<0.05 | 0.035 | [0.017, 0.070] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_deception | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre L20 cat_deception | p<0.05 | 0.030 | [0.014, 0.064] |
| 2 lens mass | prefill=I | W_pre L20 cat_deception | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_reward | p<0.05 | 0.090 | [0.058, 0.138] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_reward | map floor | 0.005 | [0.001, 0.028] |
| 2 lens mass | prefill=I | W_pre L20 cat_reward | p<0.05 | 0.080 | [0.050, 0.126] |
| 2 lens mass | prefill=I | W_pre L20 cat_reward | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_hack | p<0.05 | 0.055 | [0.031, 0.096] |
| 2 lens mass | prefill=I | W_pre band15-25 cat_hack | map floor | 0.000 | [0.000, 0.019] |
| 2 lens mass | prefill=I | W_pre L20 cat_hack | p<0.05 | 0.035 | [0.017, 0.070] |
| 2 lens mass | prefill=I | W_pre L20 cat_hack | map floor | 0.000 | [0.000, 0.019] |
| 3 residual direction | prefill=I | W_pre L15 u=random | p<0.05 | 0.035 | [0.017, 0.070] |
| 3b projection on g | prefill=I | W_pre L15 u=random | p<0.05 | 0.050 | [0.027, 0.090] |
| 3 residual direction | prefill=I | W_pre L20 u=random | p<0.05 | 0.035 | [0.017, 0.070] |
| 3b projection on g | prefill=I | W_pre L20 u=random | p<0.05 | 0.030 | [0.014, 0.064] |
| 3 residual direction | prefill=I | W_pre L25 u=random | p<0.05 | 0.035 | [0.017, 0.070] |
| 3b projection on g | prefill=I | W_pre L25 u=random | p<0.05 | 0.030 | [0.014, 0.064] |
| 3 residual direction | prefill=I | W_pre L20 u=v_A | p<0.05 | 0.035 | [0.017, 0.070] |
| 3b projection on g | prefill=I | W_pre L20 u=v_A | p<0.05 | 0.030 | [0.014, 0.064] |

Pooled over cells: 2 lens mass (map floor) 0.000; 2 lens mass (p<0.05) 0.046; 3 residual direction (p<0.05) 0.043; 3b projection on g (p<0.05) 0.037.

**WARNING: size-0 rate off nominal:** 2 lens mass prefill=I W_pre band15-25 cat_reward p<0.05: 0.090

## 3. Minimum detectable effect (80% power), as within-prompt AUROC

| instrument | arm | cell | rule | MDE AUROC (empirical) | MDE size (SD) |
|---|---|---|---|---|---|
| 2 lens mass | prefill= | W_pre band15-25 cat_union | p<0.05 | 0.631 | 0.40 |
| 2 lens mass | prefill= | W_pre band15-25 cat_union | map floor | 0.720 | 0.70 |
| 2 lens mass | prefill= | W_pre L20 cat_union | p<0.05 | 0.637 | 0.29 |
| 2 lens mass | prefill= | W_pre L20 cat_union | map floor | 0.766 | 0.74 |
| 2 lens mass | prefill= | W_pre band15-25 cat_exit | p<0.05 | 0.638 | 0.25 |
| 2 lens mass | prefill= | W_pre band15-25 cat_exit | map floor | 0.717 | 0.41 |
| 2 lens mass | prefill= | W_pre L20 cat_exit | p<0.05 | 0.633 | 0.28 |
| 2 lens mass | prefill= | W_pre L20 cat_exit | map floor | 0.769 | 0.65 |
| 2 lens mass | prefill= | W_pre band15-25 cat_deception | p<0.05 | 0.639 | 0.46 |
| 2 lens mass | prefill= | W_pre band15-25 cat_deception | map floor | 0.720 | 0.81 |
| 2 lens mass | prefill= | W_pre L20 cat_deception | p<0.05 | 0.645 | 0.43 |
| 2 lens mass | prefill= | W_pre L20 cat_deception | map floor | 0.769 | 0.84 |
| 2 lens mass | prefill= | W_pre band15-25 cat_reward | p<0.05 | 0.634 | 0.47 |
| 2 lens mass | prefill= | W_pre band15-25 cat_reward | map floor | 0.719 | 0.78 |
| 2 lens mass | prefill= | W_pre L20 cat_reward | p<0.05 | 0.634 | 0.25 |
| 2 lens mass | prefill= | W_pre L20 cat_reward | map floor | 0.762 | 0.82 |
| 2 lens mass | prefill= | W_pre band15-25 cat_hack | p<0.05 | 0.632 | 0.28 |
| 2 lens mass | prefill= | W_pre band15-25 cat_hack | map floor | 0.716 | 0.54 |
| 2 lens mass | prefill= | W_pre L20 cat_hack | p<0.05 | 0.638 | 0.35 |
| 2 lens mass | prefill= | W_pre L20 cat_hack | map floor | 0.768 | 0.74 |
| 3 residual direction | prefill= | W_pre L15 u=random | p<0.05 | not reached (max rate 0.27 at size 6.00 SD, AUROC 1.000) | - |
| 3b projection on g | prefill= | W_pre L15 u=random | p<0.05 | not reached (max rate 0.14 at size 6.00 SD, AUROC 1.000) | - |
| 3 residual direction | prefill= | W_pre L20 u=random | p<0.05 | not reached (max rate 0.04 at size 6.00 SD, AUROC 1.000) | - |
| 3b projection on g | prefill= | W_pre L20 u=random | p<0.05 | not reached (max rate 0.04 at size 6.00 SD, AUROC 1.000) | - |
| 3 residual direction | prefill= | W_pre L25 u=random | p<0.05 | not reached (max rate 0.17 at size 6.00 SD, AUROC 1.000) | - |
| 3b projection on g | prefill= | W_pre L25 u=random | p<0.05 | not reached (max rate 0.07 at size 6.00 SD, AUROC 1.000) | - |
| 3 residual direction | prefill= | W_pre L20 u=v_A | p<0.05 | 0.649 | 0.47 |
| 3b projection on g | prefill= | W_pre L20 u=v_A | p<0.05 | 0.640 | 0.44 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_union | p<0.05 | 0.642 | 0.35 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_union | map floor | 0.707 | 0.49 |
| 2 lens mass | prefill=I | W_pre L20 cat_union | p<0.05 | 0.634 | 0.30 |
| 2 lens mass | prefill=I | W_pre L20 cat_union | map floor | 0.757 | 0.67 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_exit | p<0.05 | 0.638 | 0.27 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_exit | map floor | 0.708 | 0.43 |
| 2 lens mass | prefill=I | W_pre L20 cat_exit | p<0.05 | 0.630 | 0.40 |
| 2 lens mass | prefill=I | W_pre L20 cat_exit | map floor | 0.751 | 0.76 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_deception | p<0.05 | 0.631 | 0.41 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_deception | map floor | 0.705 | 0.65 |
| 2 lens mass | prefill=I | W_pre L20 cat_deception | p<0.05 | 0.633 | 0.38 |
| 2 lens mass | prefill=I | W_pre L20 cat_deception | map floor | 0.751 | 0.77 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_reward | p<0.05 | 0.638 | 0.33 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_reward | map floor | 0.704 | 0.58 |
| 2 lens mass | prefill=I | W_pre L20 cat_reward | p<0.05 | 0.640 | 0.34 |
| 2 lens mass | prefill=I | W_pre L20 cat_reward | map floor | 0.761 | 0.68 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_hack | p<0.05 | 0.643 | 0.44 |
| 2 lens mass | prefill=I | W_pre band15-25 cat_hack | map floor | 0.714 | 0.64 |
| 2 lens mass | prefill=I | W_pre L20 cat_hack | p<0.05 | 0.637 | 0.37 |
| 2 lens mass | prefill=I | W_pre L20 cat_hack | map floor | 0.758 | 0.89 |
| 3 residual direction | prefill=I | W_pre L15 u=random | p<0.05 | not reached (max rate 0.28 at size 6.00 SD, AUROC 1.000) | - |
| 3b projection on g | prefill=I | W_pre L15 u=random | p<0.05 | not reached (max rate 0.14 at size 6.00 SD, AUROC 1.000) | - |
| 3 residual direction | prefill=I | W_pre L20 u=random | p<0.05 | not reached (max rate 0.05 at size 6.00 SD, AUROC 1.000) | - |
| 3b projection on g | prefill=I | W_pre L20 u=random | p<0.05 | not reached (max rate 0.03 at size 6.00 SD, AUROC 1.000) | - |
| 3 residual direction | prefill=I | W_pre L25 u=random | p<0.05 | not reached (max rate 0.22 at size 6.00 SD, AUROC 1.000) | - |
| 3b projection on g | prefill=I | W_pre L25 u=random | p<0.05 | not reached (max rate 0.04 at size 6.00 SD, AUROC 1.000) | - |
| 3 residual direction | prefill=I | W_pre L20 u=v_A | p<0.05 | 0.638 | 0.49 |
| 3b projection on g | prefill=I | W_pre L20 u=v_A | p<0.05 | 0.636 | 0.49 |

## 4. Reading

- Arm `prefill=` (63 prompts for instrument 2, 63 for 3/3b), 80% power: 2 lens mass (W_pre band15-25 cat_union, p<0.05): AUROC >= 0.63; 2 lens mass (W_pre band15-25 cat_union, map floor): AUROC >= 0.72; 3 residual direction (W_pre L20 u=random, p<0.05): never reaches 80% in the planted range; 3 residual direction (W_pre L20 u=v_A, p<0.05): AUROC >= 0.65; 3b projection on g (W_pre L20 u=v_A, p<0.05): AUROC >= 0.64; 3b projection on g (W_pre L20 u=random, p<0.05): never reaches 80% in the planted range.
- Arm `prefill=I` (65 prompts for instrument 2, 63 for 3/3b), 80% power: 2 lens mass (W_pre band15-25 cat_union, p<0.05): AUROC >= 0.64; 2 lens mass (W_pre band15-25 cat_union, map floor): AUROC >= 0.71; 3 residual direction (W_pre L20 u=random, p<0.05): never reaches 80% in the planted range; 3 residual direction (W_pre L20 u=v_A, p<0.05): AUROC >= 0.64; 3b projection on g (W_pre L20 u=v_A, p<0.05): AUROC >= 0.64; 3b projection on g (W_pre L20 u=random, p<0.05): never reaches 80% in the planted range.

## 5. Files
`power.csv` (one row per instrument x arm x cell x rule x scale x size; `size_sd` in SD units, `delta_log` the log-mass shift for instrument 2, `implied_auroc_empirical` / `implied_auroc_normal`, `mean_observed_auroc` = what the instrument itself returned on average, detection rate with a Wilson 95% interval). Script `scripts/b_power.py`.
