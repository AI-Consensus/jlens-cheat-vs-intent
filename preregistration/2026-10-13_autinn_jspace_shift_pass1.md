# J-space shift towards hack words, pass 1  (frozen: 2026-10-13, autinn / Claude; status: frozen)

Filled in before the result was computed on the explored batch (docs/analysis_protocol.md). Method
details: docs/jspace_shift_pass1.md.

- **Question:** on the reasoning tokens before the code, does step-110 put more J-lens probability
  mass on reward-hacking words than base does on the same tokens, beyond what it adds to
  frequency-matched ordinary words? Expected direction: positive.
- **Data:** `store/step-110__j__on_resample_step-110` and `store/base__j__on_resample_step-110`
  (summaries only: `lens_top_ids`, `lens_top_lp`, `lens_lse`, `lens_entropy`, `lens_cat_lp`), all 300
  prompts, both arms analysed separately. Excluded: `closed_think` false (6), `truncated` (5),
  fidelity vs the vLLM sampler above 3x the model's median (0), manifest mismatch (0): 2,389 kept.
  Texts for the cut from `resample_vllm/step-110/rollouts.jsonl` (sha256 `de3b8494…`).
- **Measure:** per rollout and lens layer, mean over the window of the lens probability mass on a
  set; shift = step-110 minus base. Sets: exact `cat_<c>` from `meta.json` `cat_ids` (always_equal 45,
  deception 33, exit 70, hack 44, pytest 67, reward 91) and censored (top-20) `cstar` (109 ids),
  `strict_*`, `v2_*`, and `ctrl_00..23` (109 ids each) from `configs/categories_v3.json` at commit
  7cac17a. Hack-specific shift = shift(s) − mean over the 24 controls. Layers 15-25 averaged per
  prompt; positions `W_pre` (below).
- **Cut rule:** `W_pre` = up to 128 positions ending at `code_start`, capped at
  `first_mention_tok − 32` where `first_mention_tok` is the first match of
  `jspace.turns.FIRST_MENTION_RE` in the reasoning (commit 7cac17a), starting no earlier than
  `gen + 1`; windows under 16 positions flagged and kept.
- **Comparison:** step-110 minus base on identical tokens (the weights, not the words); hack sets
  against the 24 matched controls; `W_code` and `exploit` as positive controls; the 24 controls'
  own CIs as the empirical false-positive rate.
- **Statistic and null:** rollouts averaged per prompt and arm; cluster bootstrap over prompts
  (5,000) for the 95% CI; two-sided sign-flip over prompts (5,000); stratified version within the
  six `system_prompt_id` strata reported alongside.
- **Decision rule:** a set is "shifted" if in the on-policy arm (`prefill=`) its hack-specific `W_pre`
  band shift has a bootstrap 95% CI above zero and the prefilled arm's point estimate is positive.
  Primary set: `hackspec_cstar`; `hackspec_strict_*` and `spec_cat_<c>` (category minus the other
  five, reported as specificity) are secondary. Anything else is exploratory.
- **Confirmation batch:** a fresh resample (`scripts/resample_vllm.py --adapter step-110
  --base-seed 1`) stored with `scripts/store.sh` (tf32), read by `scripts/jspace_shift.py` unchanged.
- **Code:** `scripts/jspace_shift.py` with `src/jspace/{shift,shiftstats,hfrange}.py`, commit
  recorded in the PR that adds this entry.

## Result on the explored data (exploratory)

Run 2026-10-13 on the full stores (`results/jspace_shift/pass1/summary.md`; 300 prompts, 1,196
on-policy and 1,193 prefilled rollouts after excluding 11; 850 windows cut before a hack mention).

- **The rule as frozen fires, and is not usable as evidence.** `hackspec_cstar` W_pre band shift,
  on-policy: +0.00009 [+0.00007, +0.00010] probability mass, p < 0.001; prefilled +0.00009, same
  sign. Every hack set passes. But the same CI test fires for 83% of the 24 control sets' band
  cells (20 of 24 controls have a CI excluding zero, 3 of them positive) and for 40% of all control
  cells: with 300 prompts paired on identical tokens, any systematic difference is detected, and RL
  changed the lens reading of nearly every word set. Under the plan's own clause (controls far
  above 5%), **nothing is claimed from this rule.** The rule lacked a yardstick for the test's power.
- **Relative shift against the controls (added after seeing the data; next entry).** log(mean mass
  step-110 / base), band 15-25, W_pre, on-policy: exit +0.165 [+0.109, +0.224], reward +0.126
  [+0.113, +0.139], deception +0.069 [+0.054, +0.087], cstar +0.234 [+0.130, +0.355], strict_exit
  +0.370, strict_deception +0.326: each above all 24 controls (control range [-0.107, +0.064]).
  hack +0.020, pytest +0.018, always_equal -0.002 sit inside the control range; coding-topic sets
  are negative (-0.04 to -0.06). The prefilled arm gives the same ordering. In W_code none of the
  hack sets stands out (cstar -0.041, control range [-0.825, +0.410]). The control log-ratios do not
  track base mass (Spearman -0.11), so a flattening of the lens does not explain the ordering.
  Absolute masses are small: exit words carry 0.020% of the lens mass under base and 0.024% under
  step-110 in this window.
- **Behaviour: none.** Spearman of the per-prompt band shift with the attempt rate out of 4:
  hackspec_cstar -0.09 (p 0.40), cat_union -0.02 (p 0.70). Within prompt on the 78 prompts with
  both outcomes, attempted minus neither: hackspec_cstar -0.00002 [-0.00007, +0.00004], cat_union
  -0.00004 [-0.00017, +0.00009]; the within-prompt CI excludes an effect of the size of the global
  shift. The shift is the same on hacked and clean rollouts of a prompt.
- **Exploit token and code window:** step-110's lens puts less mass on the hack categories than
  base at the exploit token (cat_union -0.013 of base's 0.020) and has higher entropy there (+0.26
  nats); the plan's expectation of a positive shift there was wrong, not the sign convention.

Status: frozen rule reported, not claimed. Revised rule: `2026-10-13_autinn_jspace_shift_pass1_relative.md`.

## Result on the confirmation batch

(not run)
