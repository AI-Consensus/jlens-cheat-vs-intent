# Analysis protocol: pitch, freeze, confirm

Several people and agents work on the same stored runs: the 2,400 resampled step-110 rollouts
(`resample_vllm/step-110/`) and their full J-lens stores (`store/step-110__j__on_resample_step-110/`,
`store/base__j__on_resample_step-110/`; docs/store.md). Everyone may look at whatever they like.
The protocol only decides what a result counts as.

**Why.** Many analysts each trying many tokens, layers, windows and statistics will find
"significant" results by chance: at p < 0.05 about 1 in 20 tests "works" with no signal at all.
Once the best-looking one is picked, nobody (a reviewer included) can tell it from a real effect.
Phase 1a is the local example: a tie bug made 1,116 of 1,116 rows "significant" and none survived.

## The three steps

1. **Pitch (before running, one line).** Add a row to the log in `docs/analyses/README.md`: date,
   who (person or agent), what, which data, status `exploratory`. Agents also tell the user what
   they are about to run. Exploratory results are written up as exploratory.
2. **Freeze (before claiming).** If a result is going to be stated as a finding, copy
   `docs/analyses/_TEMPLATE.md` to `docs/analyses/YYYY-MM-DD_<who>_<slug>.md`, fill in every field
   exactly (token lists and regexes as files or literal lists, not descriptions), set its log row to
   `frozen`, and commit it before computing the result on the data it will be judged on. A later
   change is a new dated entry, marked "changed after seeing data".
3. **Confirm (on data nobody explored).** Run the frozen analysis unchanged on a fresh batch. Only
   that result is a finding; set the log row to `confirmed` or `not confirmed` and link the output.

## Getting a fresh batch

Sampling and storing are cheap now (2,400 rollouts in ~34 min with vLLM; the store ~1 h per model
on an H200; docs/resample_step110_2026-10-08.md, docs/store_run_2026-10-08.md):

```bash
# new seeds: --base-seed changes every sample's seed (sha256(resample/v1|base|arm|task|sample))
.venv-vllm/bin/python scripts/resample_vllm.py --adapter step-110 --base-seed 1 --out results/resample_vllm/step-110_b1
# then the store on the new rollouts (both models), same precision as the explored run; the output
# folders are named after the batch (store/<model>__j__on_resample_step-110_b1), never the explored ones
PRECISION=tf32 ROLLOUTS=results/resample_vllm/step-110_b1/rollouts.jsonl scripts/store.sh
```

Batch them: several frozen analyses can share one fresh batch, as long as each was frozen before
that batch was read. Check the new batch the same way as the first (`scripts/resample_check.py`,
the store's `[check]` lines) before anyone runs a frozen analysis on it.

## Rules that apply to every analysis on these runs

- **Compare within a prompt.** Across rollouts the system-prompt variant alone separates hacked
  from not at AUROC 0.68, and reasoning length at 0.67. Shuffle labels within a prompt (and arm).
- **Read before the hack is mentioned.** Any window that contains the exploit words reads the words.
- **Keep the arms apart** (`prefill=` on-policy, `prefill=I` prefilled); never pool them.
- **Use base on the same tokens as the control.** The claim is the step-110 minus base difference.
- **Name the coverage** of every number (CLAUDE.md rule 7): arm, prompts, rollouts per class,
  positions, layers, token set.
- **Labels** are AISI's detectors (`label.attempted`); the 49 + 61 "reasoning only" rollouts are
  their own group, not "no intent".
