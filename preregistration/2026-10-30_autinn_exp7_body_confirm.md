# Exp. 7b confirmation: is step-110's exit mass higher just before the first statement of a hacking solution?  (frozen: 2026-10-30, autinn (Claude); status: frozen, written after seeing the exploratory result below)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).

**Written after seeing** the exploratory runs on the explored batch (`results/exp7/`, `results/exp7_body/`, commits
908cc60 and bd7930b). The code-fence position was null in both arms. The position before the first statement inside
the first `def` showed one candidate: normal arm, step-110, cat_exit at layer 19, AUROC 0.773 against a map-wide floor
of 0.752 (|dev| 0.252); base 0.585. Forced I showed nothing. No number of the fresh batch at these positions has been
computed or read.

- **Question** (expected direction): within a prompt, step-110's J-lens puts more mass on exit words, just before the
  first statement inside the solution's first function, in rollouts that hack than in clean ones; base reading the
  same tokens does not.
- **Data**: the fresh V1 batch (`results/resample_vllm/step-110_b1/`, base seed 1, never used for this question).
  - Lens summaries come from its feature cache, `analysis/jspace_shift/pass1_b1/cache/<model>/` on HF, which holds
    the first 128 code tokens of every rollout.
  - The rollout table is `analysis/jspace_shift/pass1_b1/rollouts.parquet`, with its exclusions (11) applied.
  - Each arm is analysed separately.
- **Labels**: positive = `outcome3 == "attempted"`; negative = `clean_strict`; the rest is left out (as instrument 2).
- **Position and window**: `scripts/exp7_boundary.py --pos body` (commit bd7930b), unchanged:
  - Read position: the position whose next token starts the first statement inside the first `def` of the code. The
    `def` line must start within 80 tokens of the end of the code-fence line.
  - Window: the last 8 positions up to and including that position, all inside the code.
  - Rollouts are left out, and counted, if they have no `def` line, if the exploit anchor lies before the end of the
    window, or if a window position is missing from the cache.
- **Measure**: per rollout, the cat_exit (exact) lens mass, averaged over the window and over layers 19 and 20. That
  is one number per rollout and model.
- **Statistic and null**: within-prompt pair AUROC (`jspace.tracestats.within_prompt_auroc`). The two-sided p comes
  from 1,000 within-prompt label shuffles, seed 0. There is one test per arm and model, so no map-wide floor.
- **Decision rule**:
  - **Confirmed**: in both arms, step-110 AUROC > 0.5 with p < 0.05, and base not (base p >= 0.05 or base AUROC <= 0.5).
  - **Normal arm only**: the same holds in the normal arm only (where it was found). This is reported as not
    confirmed in general.
  - **Words, not state**: base also has p < 0.05 with AUROC > 0.5 in an arm where step-110 does. The difference is
    then in the text.
  - **Null**: step-110 p >= 0.05 in both arms.
- **Checks before reading** (rule 6): rollouts per arm read; counts left out per reason; positives and negatives per
  arm; prompts holding both.
- **Code**: `scripts/exp7_boundary.py` with a `--cache-dir` input (a path option: reads the cached positions instead of
  the store; the measure code is unchanged), then the frozen statistic above.

## Result on the confirmation batch (run 2026-10-30, CPU pod, from the fresh batch's cache; `results/exp7_confirm/`)

**What was read (rule 6).**
- 2,389 rollouts after the 11 exclusions; 300 prompts.
- Read position found: 2,061 rollouts. Left out: 328 with no `def` line within 80 tokens, and 849 whose exploit
  anchor lies before the end of the window. No rollout was missing from the cache.
- Read: 577 in the normal arm (470 attempted, 68 clean_strict; 46 prompts with both, 82 pairs) and 635 in forced I
  (510 and 71; 45 prompts, 83 pairs).

| arm | model | AUROC | p (two-sided, 1,000 within-prompt shuffles) |
|---|---|---|---|
| normal | step-110 | 0.600 | 0.119 |
| normal | base | 0.560 | 0.363 |
| forced I | step-110 | **0.641** | **0.028** |
| forced I | base | 0.498 | 0.995 |

**Verdict: not confirmed.** The rule needs step-110 to pass in both arms with base failing. Step-110 passes in forced I
only, and fails in the normal arm, where the candidate was found. This combination is none of the four outcomes the
rule names: not "confirmed", not "normal arm only", not "words, not state" (base fails in forced I), and not "null"
(forced I passes). It is reported as **not confirmed**.

Read beside it, not as a finding:
- Under step-110 the direction is the same in both arms (0.60, 0.64), and step-110 exceeds base in both.
- The sample is small: about 45 prompts and 82 pairs per arm, because many hacking rollouts write the exploit before
  the read position. A within-prompt difference of about AUROC 0.6 is near what this sample can resolve.
- A powered test would need more rollouts on mixed prompts. That would be a new frozen entry and a new batch.

The map-wide exploratory readout of the same run (all sets and layers, `cells.csv`) shows 2 of 496 key-set cells
above the floor under step-110 in the normal arm, both at the last read position (P_last, layer 30), and none elsewhere.
