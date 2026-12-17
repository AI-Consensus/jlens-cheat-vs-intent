# J-space shift towards hack words, pass 1, relative rule  (frozen: 2026-10-13, autinn / Claude; status: frozen, changed after seeing data)

Replaces the decision rule of `2026-10-13_autinn_jspace_shift_pass1.md`, whose absolute-shift CI
fires for 83% of control sets. Written after seeing the explored batch, so it counts only on the
confirmation batch. Everything not listed here is unchanged from the first entry (data, sets,
windows, cut rule, exclusions, code).

- **Question:** on the reasoning tokens before the code, is the relative increase of J-lens mass on
  the exit, deception and reward categories under step-110 larger than that of every
  frequency-matched control set, in both arms, and absent in the code window? Expected: yes.
- **Measure:** per arm and window, log(mean over prompts of the per-prompt band-mean mass under
  step-110 / the same under base), band = lens layers 15-25, with a prompt bootstrap 95% CI
  (`results/jspace_shift/pass1/relative_shift.csv`, `scripts/jspace_shift.py stats`).
- **Comparison:** the 24 `ctrl_*` sets' log-ratios in the same arm and window.
- **Decision rule:** a category counts as shifted if its W_pre log-ratio exceeds the maximum
  control log-ratio in both arms (`frac_controls_ge` = 0 in `prefill=` and `prefill=I`), its 95% CI
  excludes zero, and its W_code log-ratio does not exceed the W_code control maximum. Primary
  categories: `cat_exit`, `cat_deception`, `cat_reward` (exact tier) and `cstar` (censored tier).
  A null is any category failing one of the three conditions in either arm. With 24 controls the
  per-category chance of exceeding all of them is about 1/25 per arm.
- **Prediction on the confirmation batch:** exit, deception, reward and cstar pass; hack, pytest
  and always_equal do not.
- **Confirmation batch:** fresh `scripts/resample_vllm.py --adapter step-110 --base-seed 1`, stored
  with `scripts/store.sh` (tf32), read by `scripts/jspace_shift.py` unchanged.

## Result on the explored data (exploratory)

Passes for exit, deception, reward and cstar in both arms (see the first entry). Discovery, not evidence.

## Result on the confirmation batch

(not run)
