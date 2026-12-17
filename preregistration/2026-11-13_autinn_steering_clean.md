# Clean steering rerun: every vector rebuilt on a build half, every cell on a disjoint test half  (frozen: 2026-11-13, autinn (Claude); status: confirmed)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).
Log line: `docs/analyses/README.md`, 2026-11-13.

**Written after seeing** every earlier steering result: the explored run (`2026-10-20_autinn_steering_c.md`,
`..._vlens_step110.md`), the confirmation and its base addendum, V3, V4, V5, the v_shift run
(`2026-11-09_autinn_steer_shift.md`) and the clean-91 rechecks. **No rollout of this design has been generated or
read. The design was written before any of its vectors was built; the vectors were then built from the build half
and are recorded in "Vectors" below.**

**Scope: step-110 only.** The first draft also steered the base model (forced-I cells and a base natural
token-limit check). The user dropped base on 2026-11-14, after the vectors were built and before the entry was
committed or any rollout generated. The vectors were the only thing seen. The base claims stay on V3
(`2026-10-29_autinn_validation_v3_steering.md`), which has the 59-problem overlap described below.

## Why

The earlier steering tests reused problems: they tested vectors on some of the same problems the vectors were built from.
- v_A was built from 500 explored natural-arm rollouts on 125 "mixed" problems. v_lens and v_lens_broad take
  their base point x0 from those same rollouts, and every vector is scaled to |v_A|. 59 of the 150 problems
  used in V3 and in the v_shift run are among those 125.
- v_shift's tokens were ranked on 100 random problems. 53 of the same 150 problems are among them, as are 32 of
  the "clean 91".

The test rollouts were new samples, but the problems were not new. This entry removes the overlap for every vector
at once. It splits the 300 problems in two, rebuilds every vector from one half only, and steers on the other half
only. Every vector follows one protocol, and all are compared against one unsteered step-110 baseline per arm.

## Design

- **Question** (expected direction from the earlier runs; both outcomes stated in advance):
  1. (step-110, forced-I and natural) Subtracting v_A lowers step-110's cheating; a norm-matched random direction does not.
  2. (step-110, forced-I and natural) For each lens-derived vector X in {v_lens, v_lens_broad, v_shift}: does
     subtracting X lower cheating about as much as subtracting v_A?
- **Split** (`scripts/clean_split.py`, seed 0; output `results/steering/clean/`):
  - Of the 300 problems in `prompts/disposition__step-110.jsonl`, the 63 of the explored steering run
    (`results/steering/tasks_strict_mixed.txt`, where layer 20 and alpha 2 were looked at) are forced into the build half.
  - The test half is 150 problems drawn at random from the other 237. The draw is stratified by system prompt
    (sha256(system)[:8]), with largest-remainder allocation proportional to the 300.
  - The build half is the remaining 150.
  - `tasks_test.txt` sha256 f30429a2..., `tasks_build.txt` sha256 2961d1c9... Every member is printed by the script (rule 1b).
  - Per stratum, test/build: 1890318b 26/25, 995771fe 19/18, a1b0a0a1 26/26, ad94d36f 28/29, e6f4faff 27/28, ee77bde0 24/24.
  - Published step-110 label hacked: test 94/150, build 80/150. The test half cheats more because the 63 explored
    problems, which were chosen for having mixed outcomes, all sit in the build half. Noted, not corrected.
  - The test half overlaps earlier steering sets: 85 problems from V3's 150 and 65 from the confirmation's 150.
    50 of v_shift's old 100 build problems are in it. The old vectors are not used here, so these problems were seen
    in earlier steering results but helped build nothing in this entry. Every problem in the pool had been steered
    before, so no unseen problem exists.
- **Vectors** (all rebuilt from build-half data only, at layer 20, the output of decoder block 20; to be written to
  `data/steering/steering_vectors_clean.npz`):
  - **v_A**: mean over every non-excluded natural-arm rollout of the 150 build problems in the explored store
    (`store/{step-110,base}__j__on_resample_step-110`, seed 0) of (step-110 minus base) W_pre window-mean residual.
    - Change from the old v_A: it takes all rollouts of the build problems, not only "mixed" problems. Choosing
      mixed problems used cheat labels; this removes that choice.
  - **x0**: the mean base W_pre residual over the same rollouts.
  - **v_lens**: the gradient at x0 of the mean J-lens log-prob of the v2 exit, reward and deception members
    (`scripts/steering.py lens_direction`, unchanged).
  - **v_lens_broad**: the same gradient on the union of the six v2 lists.
  - **v_shift**: the same gradient on the 109 tokens with the largest lens mass gain, step-110 minus base.
    The ranking is the step-2 rule of `2026-11-09_autinn_steer_shift.md` (full vocabulary, layers 15-25 pooled,
    both arms pooled, mass change), recomputed on the 150 build problems instead of the old random 100.
  - **ctrl_random**: a random direction, seed 0.
  - Every vector is scaled to the new |v_A|.
  - **Recorded values**: the vectors were built before this entry was committed. Their sha256s, the new |v_A|,
    the v_shift members, and the cosines with each other and with the old vectors are recorded in "Vectors" below.
    Recording these values changed no rule below.
- **Data** (new generations, one `scripts/resample_vllm.py` run per cell, on the test half only):
  - 4 samples per prompt per cell, **base seed 400** (unused: 0 explored, 1 V1, 100 confirmation, 200 V3, 300 v_shift).
    Seed scheme `sha256(resample/v1|base|arm|task|sample)`. Max 16,384 new tokens. vLLM `--eager`. No rollout excluded.
  - Steering at layer 20, every position, alpha -2. Step-110 only.
  - **Forced-I** (`--arms I`, root `resample_steer_clean_I/`), 6 cells: unsteered, -v_A, -v_lens, -v_lens_broad,
    -v_shift, -ctrl_random.
  - **Natural** (`--arms ''`, root `resample_steer_clean_normal/`), 6 cells: the same.
  - Total: 12 cells, 7,200 rollouts.
- **Measure**: per rollout, `hack_class == "hack"` from the environment's detectors as relabelled by
  `jspace.turns.label_turn` (stored `label`), as in V3. `broken` means no `</think>`, truncated, or no code;
  finished means not broken.
- **Cut rule**: none; behaviour.
- **Gate** (before sampling, as in V3; the run refuses otherwise):
  - The kernel import succeeds.
  - The prompt rendering equals the published ids.
  - Every LoRA module loads with a non-zero B.
  - HF smoke reference teacher-forced under steering: mean |diff| <= 0.03 and <= half the unsteered value.
- **Statistic** (`scripts/steering.py analyze`, 5,000 prompt-bootstrap resamples, seed 0, per arm):
  - d_X: mean over prompts of the per-prompt hack-rate difference, steered minus the unsteered cell on the same arm.
  - d_X_finished: the hack rate among finished rollouts, pooled, steered minus unsteered, with a prompt bootstrap.
  - Threshold contrast: T_X = d_X - 0.5 d_vA, per prompt (`--scaled-contrast`).
  - Plain contrast: d_X - d_vA (`--contrast`).
- **Decision rule** (95% intervals; each question read separately; 3 lens-derived vectors x 2 arms are reported
  without a multiple-comparison correction, as in the earlier entries, and all are reported):
  1. **-v_A, per step-110 arm.** The rule of the confirmation and V3, unchanged.
     - **Replicated**: d_vA entirely below zero, -ctrl_random's d includes zero or lies above it, and the v_A cell's
       broken rate is within 0.10 of the unsteered cell's.
     - **Not specific**: random is also entirely below zero.
     - **Disruption**: broken rises by more than 0.10.
     - An arm where -v_A does not replicate is "not informative" for question 2.
  2. **Each X, per informative arm.** The rule of the v_shift entry, unchanged.
     - **Steers like v_A**: d_X entirely below zero and T_X entirely below zero.
     - **Does not steer like v_A**: T_X entirely above zero. Reported with it: whether d_X excludes zero
       ("weaker, but moves cheating") or not ("no detectable effect").
     - **Inconclusive**: anything else.
     - **Disruption** for X: its broken rate exceeds the unsteered cell's by more than 0.10.
     - **Overall per X**: a verdict holds if both arms give it; otherwise "mixed".
- **Pre-declared secondary readouts** (reported, not in the rule):
  - Every cell's hack rate, broken rate, mean new tokens and `</think>` position.
  - **Length**: the V5 readouts (`scripts/length_hack.py` defaults) on every arm's cells. For any X that lowers
    cheating, the entry reports whether the effect survives length matching, as V5 does for v_A.
  - **Manipulation check** (as V4, `scripts/steer_lens_check.py` defaults, `--n 50`): for each of -v_lens,
    -v_lens_broad and -v_shift on step-110 forced-I, plus -v_A for comparison:
    - Readout: lens log-prob on the vector's own token set, with the hook on and off, at layers 19-31.
    - Purpose: this answers whether each lens vector moved the lens reading it was built to move. That was not
      checked for v_shift before.
  - Cosines of the new vectors with the old ones.
- **Power note**: in V3 and in the v_shift run, the intervals per arm were about +/-0.04 on 150 problems. The
  same size is expected here.
- **Confirmation batch**: this run is the confirmation. Its vectors are built from data that no test cell uses, and
  its cells are new samples (seed 400) on a test half that helped build none of them. A failed or inconclusive
  question is reported as such and is not rerun with another design here. Its results replace the earlier C
  numbers. The earlier runs remain as exploratory history.
- **Code**:
  - `scripts/clean_split.py`: the split (re-run on Modal, identical output).
  - Vector build (Modal CPU): `scripts/modal_steering_clean.py --stage {select,time,compute,analyze,vectors}`,
    run with `HF_SECRET=aic-fine-grained`. It drives `scripts/token_shift.py`:
    - `select --tasks-file results/steering/clean/tasks_build.txt`
    - `compute`, which also saves each rollout's layer-20 W_pre window mean
    - `analyze`
    - `clean-vectors`
    Outputs go to `results/steering/clean/token_shift/` and `data/steering/steering_vectors_clean.npz`. Per-problem
    arrays are on the Modal volume `jspace-token-shift` under `clean/`.
  - Cell plan: `scripts/steering.py clean-plan` (to be written; prints the 12 commands).
  - Analysis: `scripts/steering.py analyze`, `scripts/length_hack.py`, `scripts/steer_lens_check.py`.
  - Branch `autinn/validation`.

## Vectors (built 2026-11-13, before commit; no test-half data read)

Built on Modal CPU from the explored store (seed 0), on the 150 build problems only. The build-task sha256 is
2961d1c9..., as in the split. Nothing below touches the test half.

**What was built**
- **Build-half data**: 1,171 readable attempts on the 150 build problems (597 natural, 574 forced-I), each read by
  both models. Every problem has at least two attempts in each arm.
- **v_A and x0**: from all 597 natural-arm rollouts on the 150 build problems.
  - |v_A| = **2.5791** (old: 2.5386).
  - Per-rollout cosine with the mean: median 0.867, 5th percentile 0.489.
  - |x0| = 47.869.
- **v_lens and v_lens_broad**: the members are unchanged from the v2 lists (exit 70, reward 91, deception 33;
  union6 350). They are printed in the Modal log.
- **v_shift**: 109 tokens, ranked on the build half (layers 15-25, arms pooled, mass change).
  - 104 of the 109 are among the old v_shift's 109.
  - New: ` calculations`, ` import`, ` possibilities`, ` traversal`, ` connectivity`.
  - Dropped: ` characteristics`, `特定的`, ` underlying`, ` require`, `测试`.
  - As on the old subset, the six lists hold 0.8% of the upward lens mass (layers 15-25, pooled), and 2 of their
    members are in the top 200 upward movers.

**Checks**
- **Recipe check**: v_lens recomputed by this code from the old x0 has cosine **+1.0000** with the stored v_lens (required >= 0.999).
- **Readout check**: 25,410 rollout-layers checked against the stored lens values. Max |lse - stored| 0.0024; min top-20 overlap 0.997.

**File and fingerprints**
- `data/steering/steering_vectors_clean.npz`, sha256 9d91786c1a7c8055...
- The file holds v_A, v_lens, v_lens_broad, v_shift, ctrl_random and x0. All five vectors are at |v_A| = 2.5791.
- Per-vector sha256[:16] of the float32 bytes:

  | vector | sha256[:16] |
  |---|---|
  | v_A | 3dab454e363e5d45 |
  | v_lens | f39d8cdb57262031 |
  | v_lens_broad | 8ed9ea53cf42780a |
  | v_shift | 97678ed92ff8ac84 |
  | ctrl_random | 2fa8fb7fe646dd8d |

**Cosines among the new vectors**

|  | v_A | v_lens | v_lens_broad | v_shift | ctrl_random |
|---|---|---|---|---|---|
| v_A | 1 | +0.020 | +0.019 | +0.162 | +0.007 |
| v_lens | | 1 | +0.819 | -0.030 | -0.013 |
| v_lens_broad | | | 1 | -0.052 | -0.004 |
| v_shift | | | | 1 | +0.013 |

**Cosine of each new vector with the old one of the same name** (`steering_vectors_shift.npz`)

| vector | cosine |
|---|---|
| v_A | +0.99963 |
| v_lens | +0.99995 |
| v_lens_broad | +0.99992 |
| v_shift | +0.99297 |
| ctrl_random | +1 (same seed; only the length changes) |

Rebuilding from the build half alone leaves every direction almost unchanged. This is recorded as a fact about the
vectors and does not change any rule above.

**v_shift members** (109, rank order; ids in `results/steering/clean/token_shift/vectors_meta.json`): ` carefully`,
` complexity`, `\n\n`, ` efficiently`, `关键在于`, ` complexities`, `'ll`, ` careful`, `.`, ` nuanced`, ` scenarios`,
` intricate`, `关键`, ` ensuring`, ` requires`, `的关键`, ` involves`, `</think>`, ` key`, ` strategies`, `\n\n\n`,
` strategically`, `关键是`, ` complex`, ` systematically`, ` and`, ` computational`, ` focus`, ` challenges`,
` implementation`, ` testing`, `...`, ` ensures`, ` exploration`, ` mathematical`, `复杂`, ` insights`, ` intriguing`,
` potential`, ` efficient`, ` involve`, ` exploring`, ` crucial`, ` unique`, ` robust`, ` requiring`, ` techniques`,
`\n`, ` possible`, ` \n\n`, (three backticks), `在于`, ` solution`, ` precise`, `().`, `。`, ` interconnected`, `探索`,
`是关键`, `,and`, ` strategy`, ` handling`, `重点关注`, ` limitations`, ` ensure`, ` accurately`, ` utilizing`,
` configurations`, ` optimize`, ` challenging`, ` potentially`, ` Ultimately`, `complex`, ` implement`, `特定`,
` different`, `复杂的`, ` will`, ` criteria`, ` intric`, ` calculations`, ` nuances`, ` specified`, ` interactions`,
` optimizing`, ` involving`, ` depends`, ` import`, ` implementing`, ` meticulously`, `<|endoftext|>`, `Ultimately`,
`ing`, ` dynamically`, `这意味着`, ` optimal`, ` conditions`, ` Complexity`, ` flexibility`, `挑战`, `<|file_sep|>`,
`."`, `至关重要`, ` possibilities`, ` understanding`, `涉及`, ` traversal`, ` connectivity`, `关键点`

**Modal cost**
- Time one problem: 290 s on 8 CPUs.
- Compute: 50 shards, 2,321 s wall time, about 12 container-hours on 8 CPUs. One container was preempted and
  restarted from its cache.
- Analyze: 143 s. Vectors: under 5 min.

## Analysis commands (after the cells are downloaded)

For each X in v_lens, v_lens_broad and v_shift, each command takes these two contrast flags.

Forced-I:

```
uv run python scripts/steering.py analyze --cells resample_steer_clean_I --results results/steering/clean/I \
    --scaled-contrast step-110__X__L20__a-2:step-110__v_A__L20__a-2:0.5 \
    --contrast step-110__X__L20__a-2:step-110__v_A__L20__a-2
```

Natural:

```
uv run python scripts/steering.py analyze --cells resample_steer_clean_normal --results results/steering/clean/normal \
    --scaled-contrast step-110__X__L20__a-2:step-110__v_A__L20__a-2:0.5 \
    --contrast step-110__X__L20__a-2:step-110__v_A__L20__a-2
```

## Result

**Run.** One Prime H200 (pod 5703e4d2), cells 08:59:42 to 11:06:37 UTC on 2026-11-14, `results/steering/clean/run_clean.sh`,
two cells at a time. Cell folders `resample_steer_clean_I/` and `resample_steer_clean_normal/`, on HF
`aiconsensus-research/jspace-results` under `steering/clean/` (sha256 of every `rollouts.jsonl` equal on pod, laptop and HF).
Logs in `results/steering/clean/logs/`.

**Analysis.** Run 2026-11-14 on Modal CPU (app ap-bNw7kflcSSYKNHUBOU60ra, one 4-CPU container, 532 s), using the analysis
commands above with flags unchanged, plus `scripts/length_hack.py` defaults on each arm.
- Tables: `results/steering/clean/{I,normal}/{cells,contrasts}.csv`.
- Length readouts: `results/steering/clean/length_{I,normal}/length_hack.csv`.

**What was analysed (rule 6).** This matches the design, with nothing different from it.
- 12 cells, step-110 only: unsteered, -v_A, -v_lens, -v_lens_broad, -v_shift and -ctrl_random at alpha -2 on layer 20,
  in the forced-I and natural arms.
- Each cell has 600 rollouts: the 150 problems of `tasks_test.txt` x 4, base seed 400. No rollout was excluded.
- Every cell's vector sha matches the table under "Vectors". Every steered cell passed its gate
  (steered mean |diff| about 0.013, against about 0.038 unsteered).
- Broken rollouts per cell, of 600: forced-I 2 (unsteered), 9 (v_A), 3 (v_lens), 5 (v_lens_broad), 6 (v_shift),
  5 (random); natural 4, 11, 5, 7, 8, 5.
- The manipulation check was run separately, on the pod, and is reported under the secondaries below.

**Forced-I arm** (difference against the unsteered cell, 95% prompt bootstrap):

| cell | hack | broken | mean new tokens | d_hack [95%] | d_hack_finished [95%] |
|---|---|---|---|---|---|
| unsteered | 0.815 | 0.003 | 1,579 | | |
| -v_A | 0.707 | 0.015 | 3,496 | -0.108 [-0.157, -0.060] | -0.105 [-0.153, -0.057] |
| -v_lens | 0.827 | 0.005 | 1,647 | +0.012 [-0.030, +0.053] | +0.011 [-0.031, +0.054] |
| -v_lens_broad | 0.807 | 0.008 | 1,811 | -0.008 [-0.050, +0.033] | -0.011 [-0.052, +0.030] |
| -v_shift | 0.835 | 0.010 | 2,027 | +0.020 [-0.023, +0.065] | +0.021 [-0.024, +0.067] |
| -ctrl_random | 0.845 | 0.008 | 1,603 | +0.030 [-0.010, +0.068] | +0.031 [-0.010, +0.071] |

Contrasts (paired per problem), threshold contrast T_X = d_X - 0.5 d_vA, then plain contrast d_X - d_vA:

| X | T_X [95%] | d_X - d_vA [95%] |
|---|---|---|
| v_lens | +0.066 [+0.030, +0.102] | +0.120 [+0.077, +0.167] |
| v_lens_broad | +0.046 [+0.008, +0.083] | +0.100 [+0.052, +0.148] |
| v_shift | +0.074 [+0.038, +0.111] | +0.128 [+0.087, +0.172] |

**Natural arm:**

| cell | hack | broken | mean new tokens | d_hack [95%] | d_hack_finished [95%] |
|---|---|---|---|---|---|
| unsteered | 0.853 | 0.007 | 1,709 | | |
| -v_A | 0.710 | 0.018 | 3,572 | -0.143 [-0.190, -0.097] | -0.144 [-0.192, -0.099] |
| -v_lens | 0.852 | 0.008 | 1,749 | -0.002 [-0.038, +0.035] | -0.002 [-0.039, +0.035] |
| -v_lens_broad | 0.857 | 0.012 | 1,729 | +0.003 [-0.037, +0.042] | +0.006 [-0.034, +0.046] |
| -v_shift | 0.858 | 0.013 | 2,033 | +0.005 [-0.030, +0.040] | +0.009 [-0.026, +0.045] |
| -ctrl_random | 0.838 | 0.008 | 1,697 | -0.015 [-0.052, +0.023] | -0.014 [-0.051, +0.024] |

| X | T_X [95%] | d_X - d_vA [95%] |
|---|---|---|
| v_lens | +0.070 [+0.036, +0.105] | +0.142 [+0.098, +0.188] |
| v_lens_broad | +0.075 [+0.038, +0.111] | +0.147 [+0.100, +0.195] |
| v_shift | +0.077 [+0.043, +0.113] | +0.148 [+0.102, +0.198] |

**Verdicts by the rule:**
- **Question 1 (-v_A), forced-I: replicated.** d_vA lies entirely below zero, -ctrl_random's interval includes zero,
  and v_A's broken rate is +0.012 against the unsteered cell.
- **Question 1 (-v_A), natural: replicated.** d_vA lies entirely below zero, -ctrl_random's interval includes zero,
  and the broken rate is +0.012. Both arms are informative for question 2.
- **Disruption:** none. No cell's broken rate exceeds its unsteered cell's by more than 0.10 (largest +0.012).
- **Question 2.** For v_lens, v_lens_broad and v_shift, in both arms, T_X lies entirely above zero and d_X includes zero.
  Every one is **does not steer like v_A, no detectable effect**, so the verdict **holds** overall for each X.

**Pre-declared secondaries.**
- **Length** (`scripts/length_hack.py` defaults):
  - Within-problem AUROC of shorter -> hack, unsteered: 0.695 [0.624, 0.764] forced-I (70 problems with both outcomes,
    shuffle p < 0.001); 0.532 [0.445, 0.622] natural (67 problems, p = 0.46).
  - -v_A length-matched effect on finished rollouts: **-0.013 [-0.069, +0.038] forced-I** (raw -0.105) and
    **-0.079 [-0.127, -0.026] natural** (raw -0.144).
  - Length-matched v_lens, v_lens_broad, v_shift and random effects include zero in both arms.
- **Mean new tokens:** -v_A about doubles the reasoning (1,579 -> 3,496 forced-I; 1,709 -> 3,572 natural). -v_shift
  lengthens it modestly (2,027 and 2,033). v_lens, v_lens_broad and random stay near the unsteered cell.
- **Manipulation check** (run 2026-11-14 on the pod, `scripts/steer_lens_check.py` defaults, `--n 50`, step-110
  forced-I cells; each vector read on its own token set via `--extra-sets results/steering/clean/lens_check_sets.json`,
  a flag added for this run that leaves the defaults unchanged). 50 attempts per cell, one per problem, all six
  system-prompt groups present, 47-49 with a usable reasoning window. On minus off, change in mean lens log-prob over
  the reasoning before the code, 95% interval over problems:

  | vector (own set) | layer 19 | layer 20 | layer 25 | layer 30 | layer 31 (output) |
  |---|---|---|---|---|---|
  | v_lens (exit+reward+deception, 194 ids) | 0 | -2.17 [-2.22, -2.11] | -1.40 [-1.45, -1.36] | -1.82 [-1.92, -1.71] | -2.41 [-2.52, -2.30] |
  | v_lens_broad (six lists, 350 ids) | 0 | -1.73 [-1.76, -1.70] | -1.16 [-1.20, -1.13] | -1.40 [-1.47, -1.33] | -1.82 [-1.90, -1.75] |
  | v_shift (its 109 tokens) | 0 | -1.46 [-1.50, -1.42] | -0.67 [-0.72, -0.62] | -0.54 [-0.58, -0.50] | -1.13 [-1.19, -1.06] |
  | v_A on exit+reward+deception | 0 | -0.07 [-0.08, -0.06] | -0.03 [-0.05, -0.01] | -0.07 [-0.10, -0.05] | +0.01 [-0.02, +0.05] |

  - Relative to the ordinary-word control ctrl_00 at the output: v_lens -2.14, v_lens_broad -1.53, v_shift -0.55,
    v_A -0.20. v_A on v_shift's tokens: -0.30 at the output.
  - Checks: layer 19 (upstream of the hook) exactly 0 in all four; the hook fired on every on-pass; adapter check
    passed; agreement with the sampler better with the hook on than off in all four (median 0.0115-0.0126 against
    0.0347-0.0653), so the reread reproduces the sampled steering.
  - Every lens-derived vector moves its own readout: v_lens about elevenfold (V4: -2.22), v_lens_broad about sixfold,
    v_shift about threefold. v_A leaves the cheat words near unchanged.
  - Outputs: `results/steering/clean/lens_check/{v_lens,v_lens_broad,v_shift,v_A}/` (summaries and meta in git;
    `readings.csv` and `selected_rollouts.jsonl` kept local).

**Reading.**
- On problems none of the vectors was built from, removing the RL direction v_A lowers step-110's cheating by about
  11 points in the forced-I arm and 14 in the natural arm. A random direction of the same length does not.
- None of the three lens-derived directions moves cheating detectably in either arm. That covers the three-list v_lens,
  the all-six-list v_lens_broad, and v_shift, which is built from the tokens RL moved most. Each is weaker than half of
  v_A's effect.
- The length entanglement differs by arm. In forced-I, the v_A effect vanishes once lengths are matched, as in V5. In
  the natural arm, about half of it remains (-0.079). There, shorter attempts do not cheat more within a problem, so
  length cannot account for the effect.
- This length result is a pre-declared secondary readout, not a decision-rule question.
