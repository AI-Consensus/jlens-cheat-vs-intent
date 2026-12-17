# Validation V1: fresh-seed confirmation of the A relative rule  (frozen: 2026-10-29, autinn (Claude); status: frozen)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).

This entry sets the operational details only. The question, measure, comparison and decision rule are those of
`2026-10-13_autinn_jspace_shift_pass1_relative.md`, unchanged, together with everything that entry inherits from
`2026-10-13_autinn_jspace_shift_pass1.md` (sets, windows, cut rule, exclusions). Its named confirmation batch is
followed: `--base-seed 1`, stored in tf32.

- **Question**: as in the relative entry. Prediction: exit, deception, reward and cstar pass; hack, pytest and
  always_equal do not.
- **Data**:
  - Generation: `scripts/resample_vllm.py --adapter step-110 --n-samples 4 --arms ,I --base-seed 1
    --out results/resample_vllm/step-110_b1` (300 prompts, both arms, 2,400 rollouts), the same settings as the
    explored run `results/resample_vllm/step-110/config.json` (vLLM 0.31, compiled, not eager; max 16,384 new
    tokens). Base seed 1 has not been used for any step-110 or base generation.
  - Store: `ROLLOUTS=results/resample_vllm/step-110_b1/rollouts.jsonl PRECISION=tf32 scripts/store.sh` ->
    `store/step-110__j__on_resample_step-110_b1/` and `store/base__j__on_resample_step-110_b1/`. The A rule reads
    the lens summaries only, so it is the same whether the store keeps all residuals or only the analysis
    windows (decided before the store run; recorded in the store's meta.json).
  - Exclusions: as in pass 1 (no `</think>`, hit the length limit, fidelity factor 3.0), reported with counts per arm.
- **Measure, cut rule, comparison, statistic, decision rule**: as in the relative entry (log-ratio of mean band
  mass, band layers 15-25, W_pre and W_code, 24 ctrl sets, prompt bootstrap 5,000, seed 0).
- **Code**: `scripts/jspace_shift.py all --rollouts results/resample_vllm/step-110_b1/rollouts.jsonl` with the
  store folders pointed at the `_b1` batch (a path option only; the analysis code is unchanged from the pass-1
  commit), outputs to `results/jspace_shift/pass1_b1/` and `data/jspace_shift/pass1_b1/`.
- **Before reading any number** (rule 6): restate from meta.json/provenance the rollouts per arm, exclusions,
  layers, saved category members; compare with this entry.

## Result on the confirmation batch (run 2026-10-29, one H200; analysis on its CPUs)

**What was generated and stored (rule 6).**
- Generation: 2,400 rollouts (300 prompts x 4 x 2 arms), base seed 1, vLLM 0.31.0 compiled, torch 2.13.0+cu130,
  rollouts sha256 f1244f74a765490e (the explored batch is de3b84949005482e).
  - Normal arm: 1,002 attempted, 197 not, 1 unclosed. Forced-I: 975, 222 and 3.
- Store: tf32, **window-only** (margin 32: W_pre and W_code +-32, the anchor positions and the last 16 prompt
  positions), with every lens summary at every position. 2,400 rollouts and 300 prompts per model, 188.4 GB each.
  - Fidelity to the sampler per rollout: median 0.0115 (max 0.0191) for step-110, 0.0969 for base. Store gate:
    none 0.0118 against base 0.1045.
  - 57 rollouts have no W_pre (1 normal, 56 forced-I; listed in `results/jspace_shift/b1_run/store_manifests/resid_windows__*.json`).
  - The store was kept on the pod's disk only, not uploaded, and is deleted with the pod. Its manifests, meta and
    window file are in `results/jspace_shift/b1_run/store_manifests/`.
- Operational differences from the explored run, none of which changes what is sampled or read:
  - driver 550 with NVIDIA's forward-compatibility libraries and the CUDA 13.0 toolkit for FlashInfer's JIT;
  - `jspace_shift.py --store-root results/store --store-tag resample_step-110_b1__win`, a path option only (fba7905).
  - `summary.md` names the explored store folders in its first line (a fixed string); the data are the `_b1`
    store's (manifests: 2,400 rollouts each).
- Exclusions: 11 ({'truncated': 7, 'closed_think': 4}; 7 normal, 4 forced-I), none for fidelity. 2,389 rollouts
  read; per arm 1,193 normal and 1,196 forced-I.
- Sets: the same members as the explored run (always_equal 45, deception 33, exit 70, hack 44, pytest 67,
  reward 91; union 350).
- Outputs: `results/jspace_shift/pass1_b1/` (`relative_shift.csv`, `summary.md`).

Relative rule (W_pre log-ratio step-110 / base, band 15-25, 95% prompt bootstrap; `frac ctrl >=` over 24
controls; W_code against its control max):

| category | normal W_pre | frac ctrl >= | forced-I W_pre | frac ctrl >= | W_code above ctrl max? | verdict |
|---|---|---|---|---|---|---|
| exit | +0.132 [+0.087, +0.185] | 0.00 | +0.115 [+0.062, +0.170] | 0.00 | no | **passes** |
| reward | +0.116 [+0.104, +0.129] | 0.00 | +0.109 [+0.095, +0.126] | 0.00 | no | **passes** |
| cstar | +0.175 [+0.093, +0.273] | 0.00 | +0.132 [+0.035, +0.231] | 0.00 | no | **passes** |
| deception | +0.049 [+0.036, +0.064] | 0.04 | +0.052 [+0.038, +0.066] | 0.04 | no | **fails** (1 of 24 controls higher in each arm) |
| hack | +0.021 | 0.12 | +0.019 | 0.17 | no | does not pass (as predicted) |
| pytest | +0.011 | 0.21 | +0.021 | 0.17 | no | does not pass (as predicted) |
| always_equal | -0.009 | 0.33 | -0.009 | 0.38 | no | does not pass (as predicted) |

Control ranges at W_pre: normal [-0.107, +0.064], forced-I [-0.109, +0.083].

**Verdict: confirmed for exit, reward and cstar; not confirmed for deception.** Hack, pytest and always_equal
do not pass, as predicted. Against the explored run (`results/jspace_shift/pass1/summary.md`, normal / forced-I):
- exit +0.132 / +0.115 against +0.165 / +0.146, somewhat smaller;
- reward +0.116 / +0.109 against +0.126 / +0.113;
- cstar +0.175 / +0.132 against +0.234 / +0.225;
- deception +0.049 / +0.052 against +0.069 / +0.063. In the explored run, deception already had one control above
  it in the forced-I arm (frac 0.04); now it has one in both arms.

Deception is positive with a CI above zero in both arms, but one of the 24 frequency-matched control sets
(ctrl_23, the highest in both batches) shifts more, so by the rule it cannot be told apart from a general shift.
The control extremes are the same sets in both batches (ctrl_07 lowest, ctrl_23 highest), with similar values.
