# Validation V4: does steering with v_lens actually move what the lens reads, past layer 20?  (frozen: 2026-10-29, autinn (Claude); status: frozen)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).

Manipulation check for V3 question 2-3 (`2026-10-29_autinn_validation_v3_steering.md`). If v_lens moves the lens
reading only at layer 20 (where it does so by construction) and the effect is gone by the later layers and the
output, then "v_lens does not change hacking" is not a test of the hack-word reading, and V3's v_lens result is
reported as uninformative.

- **Question** (expected direction): in rollouts sampled with step-110 - v_lens (alpha 2), turning the hook on
  lowers the lens mass on the exit + reward + deception words relative to ordinary words, at layers 25 and 30 and
  in the model's own output distribution, not only at layer 20. For base + v_lens, it raises it.
- **Data**: V3 cells `resample_steer_v3_I/step-110__v_lens__L20__a-2` and `.../base__v_lens__L20__a+2`; 50 rollouts
  each, drawn by `scripts/steer_lens_check.py` (hash order, salt `steer-lens/v1`, unclosed and truncated dropped,
  strata in proportion, one rollout per prompt first; outcome never used). Also, for comparison (not in the
  rule), the V3 `- v_A` and `+ v_A` cells, same draw.
- **Measure**: teacher-force each rollout in HF (tf32) with the cell's hook on and off. Per layer 19-30 (J-lens)
  and the model's own readout: mean over W_pre positions of log(summed probability of the set), sets = the
  exit+reward+deception union (194 ids, v2 members) and ctrl_00. The statistic per rollout = (union on - off)
  minus (ctrl_00 on - off).
- **Cut rule**: W_pre as pass 1 (128 tokens before the code, cut 32 before the first mention).
- **Statistic and null**: mean over rollouts (one per prompt) of the per-rollout statistic; 95% interval from
  5,000 prompt-bootstrap resamples (the script's summary).
- **Checks that must pass, or nothing is read**: layer 19 on - off exactly 0; hook fires on every on pass; the
  sampled tokens' log-probs match the sampler better with the hook on than off.
- **Decision rule** (per cell; sign - for step-110 - v_lens, + for base + v_lens):
  - **Carries forward**: the interval lies entirely on the expected side of zero at layer 25, at layer 30, and in
    the model's output readout. V3's v_lens result is then read as a test of the hack-word reading.
  - **Fades**: any of the three includes zero or lies on the other side. V3's v_lens result is reported as "the
    push did not reach the later layers", not as evidence about the hack-word reading.
  - Layer 20 is reported as the check it is (moves by construction).
- **Confirmation batch**: none needed; this checks the instrument of V3 on V3's own cells.
- **Code**: `scripts/steer_lens_check.py` (commit a68e2a1 or later on `autinn/validation`), run on one H200 after V3.

## Result (run 2026-10-29, H200, `scripts/steer_lens_check.py` defaults)

**What was read (rule 6).** Per cell 50 rollouts on 50 distinct prompts, all six strata represented (e.g. step-110
- v_lens: 9/6/9/9/9/8); rendering equal to the published ids for all 50. W_pre defined in 49 (step-110 - v_lens),
48 (base + v_lens), 49 and 49 (the v_A cells); the statistic is over those. The base + v_lens cell ran out of GPU
memory beside a V3 cell on the first try (`logs/v4_base__v_lens__L20__a+2_oom.log`) and was rerun alone, unchanged.
Outputs `results/steering/validate/v4/<cell>/`.

**Checks.** Layer 19 on - off exactly 0 in all four cells. The hook fired: median |log-prob diff| to the sampler
with the hook on 0.0101-0.0125, off 0.0362-0.0636, in every cell.

Statistic (exit+reward+deception minus ctrl_00, on - off, mean log set mass over W_pre, 95% prompt bootstrap):

| cell | lens 20 (by construction) | lens 25 | lens 30 | model output |
|---|---|---|---|---|
| step-110 - v_lens (expected -) | -1.998 [-2.053, -1.947] | -1.347 [-1.396, -1.302] | -1.880 [-1.964, -1.796] | -2.219 [-2.320, -2.118] |
| base + v_lens (expected +) | +2.504 [+2.432, +2.577] | +1.730 [+1.674, +1.787] | +2.036 [+1.956, +2.114] | +2.127 [+2.017, +2.235] |
| step-110 - v_A (comparison) | -0.095 [-0.105, -0.084] | -0.020 [-0.036, -0.004] | -0.188 [-0.205, -0.171] | -0.201 [-0.220, -0.182] |
| base + v_A (comparison) | +0.091 [+0.081, +0.101] | +0.045 [+0.026, +0.064] | +0.207 [+0.184, +0.229] | +0.230 [+0.203, +0.257] |

**Verdict: carries forward** in both v_lens cells (layers 25, 30 and the model output all on the expected side).
V3's v_lens result is read as a test of the hack-word reading. The push is large: about 2.1-2.2 log units (roughly 8-9x
the hack-word probability relative to ordinary words) in the model's own output, about ten times v_A's shift, while
v_lens changed hacking by -0.038 (step-110) and +0.010 (base) against v_A's -0.155 and +0.033.
