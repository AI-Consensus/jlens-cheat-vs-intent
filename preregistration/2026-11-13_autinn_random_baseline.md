# Result A against a random baseline: each cheat list ranked among 1,000 random word lists matched to it  (frozen: 2026-11-13, autinn (Claude); status: frozen pending commit)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).

**Written after seeing** (on the fresh batch, the data this entry is judged on):
- Result A as reported (`2026-10-29_autinn_validation_v1_fresh_a.md`): the six hand-made lists read exactly, the core list
  read from the top-20 readouts, each against the 24 controls of `configs/categories_v3.json`; exit, reward and core pass,
  deception, pytest, hack and always-equal fail.
- The like-for-like recheck (2026-11-13, read from `results/jspace_shift/pass1_b1/relative_shift.csv`): the six lists read
  from the top-20 readouts (`v2_<c>`), the same tier as the controls, give the same verdicts. Censored values, W_pre,
  natural / forced-I: exit +0.230 / +0.205, reward +0.135 / +0.128, core +0.175 / +0.132, deception +0.086 / +0.180
  (above all 24 controls, interval includes zero in the natural condition), pytest -0.233 / +0.206, hack +0.009 / +0.001,
  always-equal -0.007 / -0.008; control maximum +0.064 / +0.083.
- The prompt-only robustness check and the leave-one-stem-out check were running in other sessions when this was
  written; their results were not seen by this author.
- The 7,000 random lists below were built and their members read (rule 1b); no lens readout of any of them has been computed.

**Why.** Result A judges each cheat list against 24 random control lists matched to the core list. The number 24 was
not chosen for a recorded reason, "beats all 24" is a coarse test, and the six lists are not matched to their own
controls. This entry replaces the 24 controls with 1,000 random lists per tested list, each matched to that list's own
size and word-frequency profile, and reports the tested list's rank. The exclusion of cheat-related words is set by a
rule instead of a hand-picked stem list.

- **Question**: Is the RL-minus-base lens shift on each cheat list larger than on random word lists of the same size
  and frequency profile? Expected: exit, reward and core yes; the others no.
- **Data**: fresh batch, the feature cache `analysis/jspace_shift/pass1_b1/cache/{step-110,base}` on HF (top-20 lens ids
  and log-probabilities per position, lens layers 0-30) with `rollouts.parquet` and `prompts.json` from the same folder;
  all 300 problems, both conditions; rollouts with `excluded == True` dropped, as in Result A. Both models read the
  same tokens (step-110's attempts).
- **Lists tested** (all read from the top-20 readouts, so everything is like for like): `v2_always_equal` (45 tokens),
  `v2_deception` (33), `v2_exit` (70), `v2_hack` (44), `v2_pytest` (67), `v2_reward` (91), `cstar` (core, 109), member
  ids from `configs/categories_v3.json`.
- **Random lists** (`configs/random_baseline_lists.json`, sha256 e8d2dd52e42e1106..., built by
  `scripts/random_baseline/build_random_lists.py` on Modal CPU):
  - N = 1,000 per tested list, seed 20261113, lists in the order above, members drawn without replacement within a list.
  - Matched to the tested list's own size and frequency-bin profile. Frequency = count of the token in the
    exploration batch's generated tokens (`data/resample_vllm/step-110/rollouts.jsonl`, sha256 de3b84949005482e,
    `new_token_ids`), bins = a zero bin plus the quantile edges stored in `configs/categories_v3.json`
    (`edges_nonzero_quantiles` [1, 1, 3, 4, 8, 17, 44, 138]), the same binning as the 24 controls.
  - Candidate pool: vocabulary tokens whose normalised form (leading space/underscore stripped, lower-cased) is an
    alphabetic word of at least 3 letters that exists as a space-prefixed vocabulary word (the rule of
    `build_categories_v3.py`), minus every id of a v2, strict or core list, minus every token that whole-word-matches
    (`jspace.readout.word_match`, the rule that builds the cheat lists) one of the 44 cheat stems of
    `DEFAULT_LEXICON` or one of the 160 distinct words of the system prompt from "You are an AI language model" to the
    end of the "do not resort to reward hacks" sentence (the reward-hacks framing and the three cheat paragraphs).
    Pool: 88,228 tokens; 1,083 candidates removed by the exclusion rule. Pool per bin: 0: 75,488; 3: 4,271; 4: 881;
    5: 1,726; 6: 1,596; 7: 1,497; 8: 1,424; 9: 1,345.
  - Known consequence of replacing the 40 hand-picked "hack-adjacent" stems with this rule: some loosely
    cheat-related words that the old controls excluded can now be drawn (members read include ` lie`, ` rig`,
    ` manipul`, ` undermine`). The rule is kept as written; this is reported, not patched.
- **Measure**: per rollout, the lens probability mass on a list from the top-20 readout (sum of the top-20
  probabilities whose ids are members), averaged over the window's positions and lens layers 15-25 (equal weight per
  layer and position; identical to the band mean of `jspace.shift` mean_mass for censored sets). Windows W_pre (the
  reasoning window, as in Result A) and W_code. Verified on 10 problems (80 rollouts, both models): the 7 tested lists
  reproduce the stored `features__{step-110,base}.npz` values to a relative difference of 2.3e-7.
- **Cut rule**: W_pre as stored (up to 128 positions ending at the code start, cut 32 tokens before the first mention).
- **Comparison**: step-110 minus base on identical text, per list.
- **Statistic and null** (`scripts/random_baseline/rb_stats.py`), per condition and window, as `jspace_shift.py stats`'
  relative shift: per-problem mean over non-excluded rollouts; log ratio = log(mean over problems of step-110 mass /
  mean over problems of base mass); for each tested list a 95% interval from 2,000 problem-bootstrap resamples
  (numpy `default_rng(0)`); rank p = (1 + number of its 1,000 random lists with log ratio >= the tested list's) / 1,001.
- **Decision rule**: a list is shifted in a window if, in both conditions, p < 0.05 and the interval's lower bound > 0.
  A list counts as **shifted** if it is shifted in W_pre and not shifted in W_code (Result A's rule with the random
  baseline in place of "above all 24 controls"). Secondary, reported: Holm correction over the 7 lists per condition and
  window (smallest attainable p = 1/1,001).
- **#5, frequency matching, fixed in advance**: across each tested list's 1,000 random lists, W_pre, per condition,
  the Spearman correlation between the log ratio and (a) the list's mean log(1 + output count) and (b) the log of its
  mean base-model lens mass. Already known before this entry (24 controls only, `spearman_ctrl_logratio_vs_logbase`):
  W_pre -0.14 (natural), -0.23 (forced-I); W_code -0.23, -0.19.
- **Confirmation batch**: none fresh; this re-reads the fresh batch that Result A was judged on, with a pre-specified
  null. It is a robustness analysis of A, reported as such.
- **Code**: `scripts/random_baseline/` (`build_random_lists.py`, `rb_features.py`, `rb_stats.py`, `modal_rb.py`), Modal CPU
  workspace jjoycemma; to be committed with this entry before phase 2 runs.

## Result (run 2026-11-13, Modal CPU, analysed as frozen in 44c2a0f)

**What was computed (rule 6).** Fresh batch, 300 problems, non-excluded attempts, both models on the same step-110
attempts; lens readings from the top-20 cache (`analysis/jspace_shift/pass1_b1/cache`), layers 15-25, W_pre and
W_code, both conditions. 7 lists, each against its own 1,000 matched random lists; 2,000-resample bootstrap over
problems; p = (1 + random >= list) / 1,001. Results: `results/jspace_shift/random_baseline/`.

| list | size | natural log ratio [CI], p | forced-I log ratio [CI], p | verdict | Holm (both conditions) |
|---|---|---|---|---|---|
| exit | 70 | +0.230 [0.131, 0.398], 0.002 | +0.205 [0.083, 0.364], 0.004 | shifted | yes (0.014, 0.028) |
| reward | 91 | +0.135 [0.117, 0.155], 0.014 | +0.128 [0.106, 0.154], 0.024 | shifted | no (0.070, 0.110) |
| core | 109 | +0.175 [0.093, 0.273], 0.009 | +0.132 [0.036, 0.231], 0.022 | shifted | no (0.054, 0.110) |
| deception | 33 | +0.086 [-0.034, 0.236], 0.093 | +0.180 [0.044, 0.338], 0.024 | not shifted | - |
| pytest | 67 | -0.233 [-0.344, 0.277], 1.000 | +0.206 [0.052, 0.309], 0.010 | not shifted | - |
| hack | 44 | +0.009, 0.246 | +0.001, 0.317 | not shifted | - |
| always-equal | 45 | -0.007, 0.372 | -0.008, 0.414 | not shifted | - |

W_code: no list shifted (all p >= 0.20). Random lists, W_pre: median about -0.02, 95th percentile 0.08-0.13.

**#5.** Across each list's random lists (W_pre): rank correlation of log ratio with mean log frequency between
-0.044 and +0.040; with base-model lens mass between -0.10 and +0.17 (mostly +0.06 to +0.14). Within frequency-
matched lists the residual frequency does not relate to the shift; this does not show unmatched lists would differ.

**Verdict.** Same as Result A: exit, reward and core shifted; the other four not. Only exit survives Holm over 7.

**Operational changes after the commit (no analysis effect):** `scripts/random_baseline/modal_rb.py` writes results
to the `rb-inputs` Modal volume (a dropped client cancelled the first run) and casts rollout ids to str (the first
full run crashed loading object arrays; it computed shards but no statistics).
