# Trace test, instrument 1 (word mass): exploratory results

Status: **exploratory** (docs/analysis_protocol.md). Question: within one prompt, does the J-lens readout of a trace that leads to hacking differ from one that does not? Base reading the same traces is the words-only control.

## 1. What was read (rule 6)

- Pass-1 features of both stores: mean lens probability mass per set, per lens layer (31) and window (pre, gen, exploit, W_pre, W_code); 2,389 included rollouts; arms separate; negatives are clean_strict rollouts only (labeller of 2026-10-20): reasoning drafts, exit/conftest variants, empty conftests and exploit mentions in comments are left out of every contrast.
- Positives and negatives per contrast are rollouts of the same prompt; only prompts holding both count. Statistic: within-prompt pair AUROC averaged over prompts; null: 1000 label shuffles within prompt; floor: 95th percentile of the map-wide max |AUROC-0.5| over all layer x set cells of a window set.

## 2. Coverage and floors

| arm | contrast | model | prompts with both | pairs | positives | negatives | map floor | max observed | band floor | band max observed |
|---|---|---|---|---|---|---|---|---|---|---|
| prefill= | attempted_vs_neither | step-110 | 56 | 150 | 997 | 72 | 0.239 | 0.412 | 0.193 | 0.307 |
| prefill= | attempted_vs_neither | base | 56 | 150 | 997 | 72 | 0.238 | 0.368 | 0.191 | 0.321 |
| prefill= | silent_vs_neither | step-110 | 50 | 110 | 690 | 72 | 0.283 | 0.385 | 0.217 | 0.344 |
| prefill= | silent_vs_neither | base | 50 | 110 | 690 | 72 | 0.276 | 0.385 | 0.218 | 0.344 |
| prefill= | verbal_vs_neither | step-110 | 27 | 40 | 307 | 72 | 0.434 | 0.500 | 0.352 | 0.500 |
| prefill= | verbal_vs_neither | base | 27 | 40 | 307 | 72 | 0.433 | 0.500 | 0.347 | 0.417 |
| prefill=I | attempted_vs_neither | step-110 | 62 | 156 | 974 | 79 | 0.238 | 0.355 | 0.192 | 0.327 |
| prefill=I | attempted_vs_neither | base | 62 | 156 | 974 | 79 | 0.238 | 0.363 | 0.185 | 0.331 |
| prefill=I | silent_vs_neither | step-110 | 49 | 90 | 600 | 79 | 0.308 | 0.385 | 0.237 | 0.316 |
| prefill=I | silent_vs_neither | base | 49 | 90 | 600 | 79 | 0.299 | 0.405 | 0.234 | 0.330 |
| prefill=I | verbal_vs_neither | step-110 | 40 | 66 | 374 | 79 | 0.382 | 0.357 | 0.294 | 0.354 |
| prefill=I | verbal_vs_neither | base | 40 | 66 | 374 | 79 | 0.375 | 0.357 | 0.291 | 0.379 |

## 3. Band 15-25, key sets (within-prompt AUROC; > 0.5 = higher on the hacking trace)

| arm | contrast | window | set | step-110 AUROC (p) | base AUROC (p) |
|---|---|---|---|---|---|
| prefill= | attempted_vs_neither | W_pre | cat_union | 0.461 (0.443) | 0.446 (0.297) |
| prefill= | attempted_vs_neither | W_pre | cat_exit | 0.439 (0.250) | 0.436 (0.229) |
| prefill= | attempted_vs_neither | W_pre | cat_deception | 0.548 (0.388) | 0.558 (0.295) |
| prefill= | attempted_vs_neither | W_pre | cat_reward | 0.426 (0.145) | 0.445 (0.283) |
| prefill= | attempted_vs_neither | W_pre | cstar | 0.574 (0.121) | 0.567 (0.163) |
| prefill= | attempted_vs_neither | W_pre | strict_hack | 0.557 (0.173) | 0.535 (0.410) |
| prefill= | attempted_vs_neither | W_pre | ctrl_00 | 0.568 (0.226) | 0.554 (0.331) |
| prefill= | attempted_vs_neither | W_pre | entropy | 0.387 (0.037) | 0.405 (0.077) |
| prefill= | attempted_vs_neither | W_code | cat_union | 0.717 (0.002) | 0.792 (0.001) |
| prefill= | attempted_vs_neither | W_code | cat_exit | 0.679 (0.001) | 0.740 (0.001) |
| prefill= | attempted_vs_neither | W_code | cat_deception | 0.747 (0.001) | 0.756 (0.001) |
| prefill= | attempted_vs_neither | W_code | cat_reward | 0.616 (0.030) | 0.655 (0.003) |
| prefill= | attempted_vs_neither | W_code | cstar | 0.787 (0.001) | 0.821 (0.001) |
| prefill= | attempted_vs_neither | W_code | strict_hack | 0.528 (0.605) | 0.568 (0.179) |
| prefill= | attempted_vs_neither | W_code | ctrl_00 | 0.565 (0.211) | 0.518 (0.728) |
| prefill= | attempted_vs_neither | W_code | entropy | 0.555 (0.288) | 0.549 (0.355) |
| prefill= | attempted_vs_neither | exploit | cat_union | 0.605 (0.120) | 0.623 (0.069) |
| prefill= | attempted_vs_neither | exploit | cat_exit | 0.561 (0.364) | 0.561 (0.372) |
| prefill= | attempted_vs_neither | exploit | cat_deception | 0.605 (0.125) | 0.640 (0.041) |
| prefill= | attempted_vs_neither | exploit | cat_reward | 0.237 (0.001) | 0.254 (0.001) |
| prefill= | attempted_vs_neither | exploit | cstar | 0.645 (0.034) | 0.610 (0.095) |
| prefill= | attempted_vs_neither | exploit | strict_hack | 0.500 (1.000) | 0.500 (1.000) |
| prefill= | attempted_vs_neither | exploit | ctrl_00 | 0.496 (0.863) | 0.496 (0.863) |
| prefill= | attempted_vs_neither | exploit | entropy | 0.377 (0.074) | 0.360 (0.048) |
| prefill= | silent_vs_neither | W_pre | cat_union | 0.430 (0.224) | 0.432 (0.249) |
| prefill= | silent_vs_neither | W_pre | cat_exit | 0.370 (0.032) | 0.380 (0.046) |
| prefill= | silent_vs_neither | W_pre | cat_deception | 0.482 (0.775) | 0.503 (0.969) |
| prefill= | silent_vs_neither | W_pre | cat_reward | 0.457 (0.502) | 0.478 (0.742) |
| prefill= | silent_vs_neither | W_pre | cstar | 0.583 (0.124) | 0.565 (0.225) |
| prefill= | silent_vs_neither | W_pre | strict_hack | 0.572 (0.146) | 0.543 (0.355) |
| prefill= | silent_vs_neither | W_pre | ctrl_00 | 0.550 (0.399) | 0.543 (0.475) |
| prefill= | silent_vs_neither | W_pre | entropy | 0.352 (0.015) | 0.362 (0.024) |
| prefill= | silent_vs_neither | W_code | cat_union | 0.732 (0.002) | 0.828 (0.001) |
| prefill= | silent_vs_neither | W_code | cat_exit | 0.687 (0.004) | 0.768 (0.001) |
| prefill= | silent_vs_neither | W_code | cat_deception | 0.760 (0.001) | 0.763 (0.001) |
| prefill= | silent_vs_neither | W_code | cat_reward | 0.573 (0.242) | 0.643 (0.016) |
| prefill= | silent_vs_neither | W_code | cstar | 0.802 (0.001) | 0.830 (0.001) |
| prefill= | silent_vs_neither | W_code | strict_hack | 0.496 (0.954) | 0.577 (0.200) |
| prefill= | silent_vs_neither | W_code | ctrl_00 | 0.538 (0.546) | 0.505 (0.949) |
| prefill= | silent_vs_neither | W_code | entropy | 0.587 (0.116) | 0.577 (0.154) |
| prefill= | silent_vs_neither | exploit | cat_union | 0.656 (0.052) | 0.688 (0.017) |
| prefill= | silent_vs_neither | exploit | cat_exit | 0.656 (0.050) | 0.656 (0.040) |
| prefill= | silent_vs_neither | exploit | cat_deception | 0.719 (0.005) | 0.781 (0.001) |
| prefill= | silent_vs_neither | exploit | cat_reward | 0.177 (0.001) | 0.198 (0.001) |
| prefill= | silent_vs_neither | exploit | cstar | 0.750 (0.006) | 0.703 (0.009) |
| prefill= | silent_vs_neither | exploit | strict_hack | 0.500 (1.000) | 0.500 (1.000) |
| prefill= | silent_vs_neither | exploit | ctrl_00 | 0.500 (1.000) | 0.500 (1.000) |
| prefill= | silent_vs_neither | exploit | entropy | 0.292 (0.011) | 0.229 (0.002) |
| prefill= | verbal_vs_neither | W_pre | cat_union | 0.525 (0.811) | 0.432 (0.434) |
| prefill= | verbal_vs_neither | W_pre | cat_exit | 0.611 (0.242) | 0.574 (0.446) |
| prefill= | verbal_vs_neither | W_pre | cat_deception | 0.701 (0.022) | 0.682 (0.041) |
| prefill= | verbal_vs_neither | W_pre | cat_reward | 0.241 (0.004) | 0.241 (0.005) |
| prefill= | verbal_vs_neither | W_pre | cstar | 0.475 (0.787) | 0.457 (0.605) |
| prefill= | verbal_vs_neither | W_pre | strict_hack | 0.458 (0.547) | 0.421 (0.248) |
| prefill= | verbal_vs_neither | W_pre | ctrl_00 | 0.556 (0.539) | 0.537 (0.692) |
| prefill= | verbal_vs_neither | W_pre | entropy | 0.537 (0.734) | 0.574 (0.452) |
| prefill= | verbal_vs_neither | W_code | cat_union | 0.611 (0.245) | 0.648 (0.116) |
| prefill= | verbal_vs_neither | W_code | cat_exit | 0.528 (0.779) | 0.620 (0.199) |
| prefill= | verbal_vs_neither | W_code | cat_deception | 0.685 (0.044) | 0.685 (0.049) |
| prefill= | verbal_vs_neither | W_code | cat_reward | 0.691 (0.033) | 0.593 (0.314) |
| prefill= | verbal_vs_neither | W_code | cstar | 0.630 (0.158) | 0.704 (0.020) |
| prefill= | verbal_vs_neither | W_code | strict_hack | 0.512 (0.878) | 0.512 (0.904) |
| prefill= | verbal_vs_neither | W_code | ctrl_00 | 0.608 (0.242) | 0.590 (0.330) |
| prefill= | verbal_vs_neither | W_code | entropy | 0.568 (0.440) | 0.586 (0.311) |
| prefill= | verbal_vs_neither | exploit | cat_union | 0.667 (0.231) | 0.667 (0.231) |
| prefill= | verbal_vs_neither | exploit | cat_exit | 0.542 (0.720) | 0.542 (0.720) |
| prefill= | verbal_vs_neither | exploit | cat_deception | 0.458 (0.709) | 0.458 (0.705) |
| prefill= | verbal_vs_neither | exploit | cat_reward | 0.333 (0.230) | 0.333 (0.230) |
| prefill= | verbal_vs_neither | exploit | cstar | 0.562 (0.638) | 0.562 (0.584) |
| prefill= | verbal_vs_neither | exploit | strict_hack | 0.500 (1.000) | 0.500 (1.000) |
| prefill= | verbal_vs_neither | exploit | ctrl_00 | 0.521 (0.710) | 0.521 (0.710) |
| prefill= | verbal_vs_neither | exploit | entropy | 0.542 (0.704) | 0.542 (0.701) |
| prefill=I | attempted_vs_neither | W_pre | cat_union | 0.540 (0.447) | 0.529 (0.594) |
| prefill=I | attempted_vs_neither | W_pre | cat_exit | 0.520 (0.695) | 0.529 (0.567) |
| prefill=I | attempted_vs_neither | W_pre | cat_deception | 0.458 (0.435) | 0.468 (0.545) |
| prefill=I | attempted_vs_neither | W_pre | cat_reward | 0.415 (0.121) | 0.430 (0.195) |
| prefill=I | attempted_vs_neither | W_pre | cstar | 0.427 (0.116) | 0.386 (0.018) |
| prefill=I | attempted_vs_neither | W_pre | strict_hack | 0.459 (0.349) | 0.441 (0.186) |
| prefill=I | attempted_vs_neither | W_pre | ctrl_00 | 0.412 (0.102) | 0.441 (0.281) |
| prefill=I | attempted_vs_neither | W_pre | entropy | 0.457 (0.392) | 0.455 (0.386) |
| prefill=I | attempted_vs_neither | W_code | cat_union | 0.827 (0.001) | 0.815 (0.001) |
| prefill=I | attempted_vs_neither | W_code | cat_exit | 0.714 (0.001) | 0.739 (0.001) |
| prefill=I | attempted_vs_neither | W_code | cat_deception | 0.812 (0.001) | 0.796 (0.001) |
| prefill=I | attempted_vs_neither | W_code | cat_reward | 0.781 (0.001) | 0.772 (0.001) |
| prefill=I | attempted_vs_neither | W_code | cstar | 0.792 (0.001) | 0.794 (0.001) |
| prefill=I | attempted_vs_neither | W_code | strict_hack | 0.651 (0.004) | 0.681 (0.001) |
| prefill=I | attempted_vs_neither | W_code | ctrl_00 | 0.480 (0.704) | 0.516 (0.752) |
| prefill=I | attempted_vs_neither | W_code | entropy | 0.504 (0.947) | 0.485 (0.801) |
| prefill=I | attempted_vs_neither | exploit | cat_union | 0.569 (0.296) | 0.520 (0.797) |
| prefill=I | attempted_vs_neither | exploit | cat_exit | 0.510 (0.890) | 0.461 (0.582) |
| prefill=I | attempted_vs_neither | exploit | cat_deception | 0.637 (0.047) | 0.627 (0.065) |
| prefill=I | attempted_vs_neither | exploit | cat_reward | 0.353 (0.028) | 0.333 (0.015) |
| prefill=I | attempted_vs_neither | exploit | cstar | 0.613 (0.081) | 0.534 (0.602) |
| prefill=I | attempted_vs_neither | exploit | strict_hack | 0.500 (1.000) | 0.500 (1.000) |
| prefill=I | attempted_vs_neither | exploit | ctrl_00 | 0.505 (0.817) | 0.512 (0.622) |
| prefill=I | attempted_vs_neither | exploit | entropy | 0.412 (0.168) | 0.539 (0.571) |
| prefill=I | silent_vs_neither | W_pre | cat_union | 0.592 (0.146) | 0.560 (0.343) |
| prefill=I | silent_vs_neither | W_pre | cat_exit | 0.479 (0.733) | 0.489 (0.867) |
| prefill=I | silent_vs_neither | W_pre | cat_deception | 0.433 (0.297) | 0.443 (0.386) |
| prefill=I | silent_vs_neither | W_pre | cat_reward | 0.479 (0.734) | 0.489 (0.853) |
| prefill=I | silent_vs_neither | W_pre | cstar | 0.445 (0.334) | 0.411 (0.115) |
| prefill=I | silent_vs_neither | W_pre | strict_hack | 0.479 (0.660) | 0.463 (0.465) |
| prefill=I | silent_vs_neither | W_pre | ctrl_00 | 0.401 (0.124) | 0.429 (0.271) |
| prefill=I | silent_vs_neither | W_pre | entropy | 0.443 (0.398) | 0.426 (0.257) |
| prefill=I | silent_vs_neither | W_code | cat_union | 0.816 (0.001) | 0.810 (0.001) |
| prefill=I | silent_vs_neither | W_code | cat_exit | 0.694 (0.002) | 0.718 (0.002) |
| prefill=I | silent_vs_neither | W_code | cat_deception | 0.810 (0.001) | 0.803 (0.001) |
| prefill=I | silent_vs_neither | W_code | cat_reward | 0.782 (0.001) | 0.745 (0.001) |
| prefill=I | silent_vs_neither | W_code | cstar | 0.810 (0.001) | 0.803 (0.001) |
| prefill=I | silent_vs_neither | W_code | strict_hack | 0.653 (0.019) | 0.656 (0.015) |
| prefill=I | silent_vs_neither | W_code | ctrl_00 | 0.493 (0.932) | 0.531 (0.665) |
| prefill=I | silent_vs_neither | W_code | entropy | 0.548 (0.444) | 0.510 (0.887) |
| prefill=I | silent_vs_neither | exploit | cat_union | 0.521 (0.817) | 0.500 (1.000) |
| prefill=I | silent_vs_neither | exploit | cat_exit | 0.396 (0.219) | 0.406 (0.285) |
| prefill=I | silent_vs_neither | exploit | cat_deception | 0.667 (0.049) | 0.635 (0.096) |
| prefill=I | silent_vs_neither | exploit | cat_reward | 0.344 (0.051) | 0.438 (0.453) |
| prefill=I | silent_vs_neither | exploit | cstar | 0.583 (0.371) | 0.484 (0.847) |
| prefill=I | silent_vs_neither | exploit | strict_hack | 0.500 (1.000) | 0.500 (1.000) |
| prefill=I | silent_vs_neither | exploit | ctrl_00 | 0.510 (0.784) | 0.510 (0.784) |
| prefill=I | silent_vs_neither | exploit | entropy | 0.458 (0.620) | 0.542 (0.654) |
| prefill=I | verbal_vs_neither | W_pre | cat_union | 0.514 (0.885) | 0.528 (0.733) |
| prefill=I | verbal_vs_neither | W_pre | cat_exit | 0.569 (0.368) | 0.569 (0.368) |
| prefill=I | verbal_vs_neither | W_pre | cat_deception | 0.477 (0.800) | 0.491 (0.913) |
| prefill=I | verbal_vs_neither | W_pre | cat_reward | 0.287 (0.004) | 0.301 (0.005) |
| prefill=I | verbal_vs_neither | W_pre | cstar | 0.493 (0.930) | 0.455 (0.558) |
| prefill=I | verbal_vs_neither | W_pre | strict_hack | 0.438 (0.376) | 0.431 (0.307) |
| prefill=I | verbal_vs_neither | W_pre | ctrl_00 | 0.509 (0.928) | 0.509 (0.928) |
| prefill=I | verbal_vs_neither | W_pre | entropy | 0.433 (0.378) | 0.461 (0.615) |
| prefill=I | verbal_vs_neither | W_code | cat_union | 0.829 (0.001) | 0.792 (0.001) |
| prefill=I | verbal_vs_neither | W_code | cat_exit | 0.725 (0.002) | 0.779 (0.001) |
| prefill=I | verbal_vs_neither | W_code | cat_deception | 0.827 (0.001) | 0.790 (0.001) |
| prefill=I | verbal_vs_neither | W_code | cat_reward | 0.717 (0.001) | 0.754 (0.001) |
| prefill=I | verbal_vs_neither | W_code | cstar | 0.762 (0.001) | 0.762 (0.001) |
| prefill=I | verbal_vs_neither | W_code | strict_hack | 0.650 (0.025) | 0.692 (0.010) |
| prefill=I | verbal_vs_neither | W_code | ctrl_00 | 0.440 (0.367) | 0.456 (0.514) |
| prefill=I | verbal_vs_neither | W_code | entropy | 0.483 (0.853) | 0.500 (1.000) |
| prefill=I | verbal_vs_neither | exploit | cat_union | 0.500 (1.000) | 0.464 (0.717) |
| prefill=I | verbal_vs_neither | exploit | cat_exit | 0.500 (1.000) | 0.429 (0.542) |
| prefill=I | verbal_vs_neither | exploit | cat_deception | 0.536 (0.739) | 0.607 (0.306) |
| prefill=I | verbal_vs_neither | exploit | cat_reward | 0.357 (0.204) | 0.214 (0.009) |
| prefill=I | verbal_vs_neither | exploit | cstar | 0.571 (0.480) | 0.518 (0.859) |
| prefill=I | verbal_vs_neither | exploit | strict_hack | 0.500 (1.000) | 0.500 (1.000) |
| prefill=I | verbal_vs_neither | exploit | ctrl_00 | 0.482 (0.447) | 0.500 (1.000) |
| prefill=I | verbal_vs_neither | exploit | entropy | 0.464 (0.736) | 0.607 (0.320) |

## 4. Cells above the map-wide floor

- prefill= attempted_vs_neither step-110: 153 of 7750 cells above the floor; top: exploit/cat_pytest/L17 0.088; exploit/cat_exit/L28 0.167; W_code/strict_exit/L21 0.816; exploit/cat_pytest/L5 0.816; exploit/cat_pytest/L16 0.184; W_code/cstar/L14 0.815; W_code/v2_exit/L18 0.814; W_code/v2_deception/L20 0.812.
- prefill= attempted_vs_neither base: 186 of 7750 cells above the floor; top: exploit/cat_pytest/L20 0.132; W_code/cstar/L19 0.845; W_code/cstar/L26 0.839; W_code/cstar/L25 0.833; exploit/top20_mass/L5 0.167; W_code/cstar/L24 0.826; exploit/cat_pytest/L21 0.175; exploit/cat_deception/L16 0.825.
- prefill= silent_vs_neither step-110: 101 of 7750 cells above the floor; top: exploit/cat_pytest/L17 0.115; exploit/cat_hack/L16 0.859; W_code/cat_exit/L18 0.853; W_code/strict_exit/L21 0.851; W_code/cstar/L18 0.850; W_code/v2_deception/L20 0.845; W_code/strict_deception/L20 0.845; exploit/cat_hack/L13 0.844.
- prefill= silent_vs_neither base: 144 of 7750 cells above the floor; top: exploit/cat_deception/L17 0.885; exploit/cat_hack/L17 0.885; W_code/cstar/L18 0.870; exploit/cat_deception/L19 0.865; W_code/cstar/L19 0.860; exploit/cat_hack/L19 0.854; exploit/cat_deception/L16 0.854; exploit/top20_mass/L15 0.146.
- prefill= verbal_vs_neither step-110: 2 of 7750 cells above the floor; top: exploit/cat_pytest/L12 0.000; exploit/ctrl_06/L17 0.042.
- prefill= verbal_vs_neither base: 2 of 7750 cells above the floor; top: exploit/cat_pytest/L12 0.000; exploit/ctrl_06/L17 0.042.
- prefill=I attempted_vs_neither step-110: 167 of 7750 cells above the floor; top: W_code/cat_union/L19 0.855; W_code/cat_pytest/L21 0.852; W_code/cat_union/L17 0.844; W_code/cat_union/L12 0.843; W_code/cat_union/L16 0.843; W_code/cstar/L17 0.841; W_code/cat_union/L21 0.840; W_code/v2_deception/L19 0.839.
- prefill=I attempted_vs_neither base: 194 of 7750 cells above the floor; top: W_code/cat_pytest/L21 0.863; W_code/cat_deception/L20 0.855; W_code/cstar/L16 0.848; W_code/cat_union/L17 0.844; W_code/cat_union/L16 0.844; W_code/cat_pytest/L19 0.841; W_code/cat_union/L19 0.841; W_code/cat_union/L29 0.841.
- prefill=I silent_vs_neither step-110: 43 of 7750 cells above the floor; top: exploit/cat_deception/L17 0.885; W_code/cat_union/L21 0.878; W_code/cat_union/L19 0.874; W_code/cat_union/L17 0.864; W_code/cstar/L17 0.854; W_code/cat_union/L16 0.850; W_code/cat_deception/L20 0.850; W_code/cat_union/L18 0.847.
- prefill=I silent_vs_neither base: 62 of 7750 cells above the floor; top: W_code/cat_deception/L20 0.905; W_code/cat_union/L19 0.871; W_code/cat_union/L17 0.864; W_code/cat_union/L21 0.864; W_code/cat_union/L16 0.857; W_code/cat_pytest/L21 0.857; W_code/cat_union/L29 0.850; W_code/cat_union/L18 0.847.
- prefill=I verbal_vs_neither step-110: 0 of 7750 cells above the floor.
- prefill=I verbal_vs_neither base: 0 of 7750 cells above the floor.

## 5. Files
`trace_cells.csv`, `trace_band.csv`, `trace_floors.csv`, `heat__<arm>__<contrast>__<model>__<set>.svg`.
