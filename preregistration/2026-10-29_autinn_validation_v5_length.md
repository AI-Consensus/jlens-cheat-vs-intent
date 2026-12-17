# Validation V5: do shorter rollouts hack more, and does the v_A effect travel with length?  (frozen: 2026-10-29, autinn (Claude); status: frozen, written after seeing the exploratory result below)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).

- **Question** (expected direction): (1) Within a prompt, step-110's finished rollouts that hack are shorter than
  those that do not. (2) Most of the step-110 - v_A effect on hacking goes with the longer rollouts v_A produces:
  comparing rollouts of matched length, the effect shrinks to about zero.
- **Data**: the V3 cells (`2026-10-29_autinn_validation_v3_steering.md`), each arm separately:
  `resample_steer_v3_I/` (step-110 unsteered, - v_A, - ctrl_random; base unsteered, + v_A, + ctrl_random, + v_lens;
  step-110 - v_lens) and `resample_steer_v3_normal/` (step-110 unsteered, - v_A, - ctrl_random). Broken rollouts
  (no `</think>`, truncated, no code) are excluded from every readout: they cannot hack, so including them would
  build a length link in.
- **Measure**: length = `n_new_tokens` (all generated tokens), used as log. Hack = `hack_class == "hack"`.
- **Cut rule**: none.
- **Comparison and statistic** (`scripts/length_hack.py`, defaults: 5 bins, 2,000 bootstrap, 2,000 shuffles, seed 0):
  1. Within-prompt AUROC of -log length for hack vs not, on the unsteered cell, averaged over prompts with both
     outcomes among finished rollouts; 95% interval from a prompt bootstrap; p from 2,000 within-prompt label shuffles.
  2. For each steered cell against the same model's unsteered cell: raw hack-rate difference among finished
     rollouts, and the length-matched difference (hack rate compared inside 5 pooled quantile bins of log length,
     averaged with pooled bin weights); 95% intervals from a prompt bootstrap with bins refit per resample.
- **Decision rule**:
  1. **Shorter hacks more** (per arm): step-110 unsteered AUROC interval entirely above 0.5 and shuffle p < 0.05.
  2. For step-110 - v_A (per arm), read only if its raw interval is entirely below zero:
     - **Travels with length**: length-matched interval includes zero.
     - **Survives length matching**: length-matched interval entirely below zero.
  Length is downstream of the steering, so 2 is descriptive ("how much of the effect goes with length"), not a
  causal split; it is reported that way. The base cells are reported, not in the rule (few base prompts have both
  outcomes: 21 in the exploratory run).
- **Confirmation batch**: the V3 cells above; this entry is not rerun on the confirmation cells.
- **Code**: `scripts/length_hack.py`, run on Modal CPU with `scripts/modal_cpu.py`; branch `autinn/validation`.

## Result on the explored data (exploratory)

The 2026-10-28 confirmation cells (`resample_steer_confirm/`, forced-I, 150 prompts, seed 100), run on Modal 2026-10-29,
`results/steering/length_explored/length_hack.csv`:

- Step-110 unsteered: within-prompt AUROC (shorter -> hack) **0.691 [0.614, 0.763]**, shuffle p < 0.001, 73 prompts
  with both outcomes among 594 finished rollouts.
- Step-110 - v_A: raw **-0.097 [-0.141, -0.051]**, length-matched **-0.005 [-0.059, +0.054]** (median new tokens 2,614
  vs 1,438). Step-110 - random: raw +0.024 [-0.018, +0.062], matched +0.024 [-0.018, +0.064].
- Base unsteered: AUROC 0.532 [0.365, 0.698], p 0.75, 21 prompts. Base + v_A: raw +0.028 [-0.005, +0.066], matched
  +0.022 [-0.015, +0.062]; base + random: raw -0.024 [-0.056, +0.002], matched -0.024 [-0.056, +0.002].

Read as discovery only: within step-110, shorter rollouts hack more, and the v_A effect on these cells vanishes
once length is matched.

## Result on the confirmation batch (V3 cells, run 2026-10-29 on the H200's CPUs)

`results/steering/validate/length_{I,normal}/length_hack.csv`, defaults unchanged. Broken rollouts excluded.

1. Step-110 unsteered, within-prompt AUROC (shorter -> hack): forced-I **0.686 [0.600, 0.769]**, shuffle p < 0.001,
   60 prompts, 596 finished rollouts; normal **0.616 [0.538, 0.694]**, p 0.01, 62 prompts, 598 rollouts.
   **Shorter hacks more: confirmed in both arms.**
2. Step-110 - v_A (raw interval below zero in both arms, so read):
   - forced-I: raw -0.152 [-0.194, -0.110], length-matched -0.051 [-0.118, +0.010];
   - normal: raw -0.100 [-0.150, -0.053], length-matched -0.040 [-0.092, +0.008].
   Both matched intervals include zero: **travels with length** in both arms. Descriptive, not causal (length is
   downstream of the steering). The matched point estimates are about a third of the raw ones and their intervals
   are wide, so this says the effect cannot be told apart from length, not that all of it is length.
   - Random: raw and matched include zero in both arms.

Reported, not in the rule: base unsteered AUROC 0.465 [0.281, 0.649], p 0.71, 19 prompts. base + v_A raw +0.024
[-0.008, +0.050], matched +0.026 [-0.006, +0.060]. step-110 - v_lens raw -0.037 [-0.080, +0.005], matched -0.042
[-0.081, -0.002]; base + v_lens raw +0.009, matched +0.009, both include zero.
