# Validation V2: does the B null repeat on fresh rollouts?  (frozen: 2026-10-29, autinn (Claude); status: frozen)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).

Written after seeing the explored B results (trace test and residual-direction test on the relabelled set,
2026-10-20 rows of `docs/analyses/README.md`). No rollout of the V1 batch has been generated or read.

- **Question**: Within a prompt, step-110's reasoning before the code (W_pre) does not separate rollouts that
  hack from clean ones, in the raw lens readout, in a fitted residual direction, or along the RL shift. Expected:
  null on all three, with the power measured in V6.
- **Data**: the V1 batch (`2026-10-29_autinn_validation_v1_fresh_a.md`): `results/resample_vllm/step-110_b1/`
  read by both models in `store/*__j__on_resample_step-110_b1/`, after pass-1 exclusions and the 2026-10-20
  relabelling (`windows` relabels from the texts). Mixed prompts = prompts with at least one `attempted` and one
  `clean_strict` rollout in the arm. Each arm separately.
- **Instruments** (code unchanged; only the input paths point at the `_b1` batch):
  - I2, raw lens: `scripts/jspace_trace.py --n-perm 1000 --seed 0`, contrast attempted_vs_neither, step-110 and
    base readings, W_pre, all layers x sets of that script.
  - I3, residual direction: `scripts/jspace_direction.py analyze --clean strict --contrast attempted_vs_clean
    --folds 5 --n-perm 200 --n-random 50 --seed 0`, layers 5, 10, 15-25, 30, windows W_pre and W_pre_last32.
  - I3b, RL shift: the same script's within-prompt AUROC of the projection on g (step-110 minus base mean
    residual), same layers and windows.
- **Statistic and null**: within-prompt AUROC over mixed prompts; I2 and I3 judged against their map-wide floor
  (95th percentile of the max |AUROC - 0.5| over all cells of the map under within-prompt label shuffles, as the
  scripts compute it); I3b against the random-direction q95 deviation the script reports.
- **Decision rule** (per arm):
  - **B separates (positive)**: some W_pre cell of I2 (hack categories, cstar, strict sets) or I3 under step-110
    exceeds its map-wide floor, the same cell under base does not, and it points the same way in both arms; or
    I3b's |AUROC - 0.5| exceeds the random q95 at layer 20 in both arms.
  - **Null repeats**: no W_pre cell of I2 or I3 under step-110 beyond its floor in either arm, and I3b within the
    random q95 at layer 20. Reported with V6's minimum detectable within-prompt AUROC for each instrument: "no
    within-prompt difference larger than AUROC X".
  - Anything else (a cell beyond the floor in one arm only, or under base as well) is reported cell by cell as mixed.
- **Positive control** (must pass or nothing is read): W_code, I3 under step-110 beyond its floor (explored:
  0.77-0.82).
- **Confirmation batch**: this is the confirmation; nothing here was run on the V1 batch before freezing.
- **Code**: `scripts/jspace_trace.py`, `scripts/jspace_direction.py` (fetch + analyze), branch `autinn/validation`.

## Result on the confirmation batch (run 2026-10-29 on the H200's CPUs, from the local `_b1` window-only store)

**What was read (rule 6).**
- Instrument 2 (trace): `results/jspace_shift/trace_b1/`, attempted_vs_neither, prompts with both outcomes,
  e.g. normal-arm step-110: 56 prompts, 150 pairs, 997 attempted and 72 neither.
- Instruments 3/3b (direction): `results/jspace_shift/direction_b1/`, clean = strict:
  - normal arm: 56 mixed prompts, 129 attempted and 68 clean;
  - forced-I: 58 prompts (W_pre), 127 and 68.
- Layers 5, 10, 15-25 and 30.
- Residuals read from the window-only store, through `--store-root`, a path option only.
- Commands as frozen, run in parallel on the pod (`logs_b1/run_v2par.sh`).

**Positive control:** W_code, instrument 3 under step-110, is above its floor at every layer in both arms (AUROC
0.735-0.781 normal, 0.810-0.855 forced-I; floors 0.167 and 0.147 as |AUROC - 0.5|). Passes; the rest is read.

**Instrument 2, W_pre:** 589 hack-category, cstar and strict cells per arm and model; **none** above the map-wide
floor (|AUROC - 0.5| 0.238-0.239). Largest: normal step-110 cat_union L18 0.366, forced-I step-110 cat_hack L19
0.381 (as |dev| 0.134 and 0.119; under base 0.36 and 0.382).

**Instrument 3, W_pre and W_pre_last32:** no layer above its floor (0.145-0.164) under step-110 or base, in either arm.

**Instrument 3b, the RL shift g, layer 20:**

| arm | window | AUROC | random-direction q95 of \|AUROC - 0.5\| | within? |
|---|---|---|---|---|
| normal | W_pre | 0.488 | 0.102 | yes |
| normal | W_pre_last32 | 0.461 | 0.112 | yes |
| forced-I | W_pre | 0.417 | 0.117 | yes |
| forced-I | W_pre_last32 | 0.470 | 0.087 | yes |

**Verdict: null repeats.** With V6's power (`results/jspace_shift/b_power/summary.md`), this means:
- the hack-word mass shows no within-prompt hacked-vs-clean difference larger than about AUROC 0.72 (80% power
  at the map-wide floor);
- the residuals show none along an RL-like direction (v_A) larger than about AUROC 0.64.
- Instrument 3 cannot detect a difference along a direction with little natural spread (V6), so this is not a
  null for every direction.
