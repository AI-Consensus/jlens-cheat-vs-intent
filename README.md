# The J-Lens Reads the Cheat, Not the Intent

Code and results for *The J-Lens Reads the Cheat, Not the Intent: Testing a Reward-Hacking Monitor on Attempts at the Same Problem* (Au-Yeung, Rutherford, Pysklo).

The Jacobian lens registers what RL changed in a reward-hacking coding model, but before the code is written it does not tell a cheating attempt from an honest attempt at the same problem, and removing its cheat-word direction changes the lens reading without changing how often the model cheats.

Accepted at the AAAI 2027 Workshop on Trustworthy Evolution of AI Agents (Trust4RSI-Agent) and the Deployable AI Workshop (DAI) at AAAI 2027 (non-archival).

[Paper](TBD) · [Data](https://huggingface.co/datasets/aiconsensus-research/jlens-reward-vs-intent)

## Results

- **Experiment 1, RL vs. base on identical text.** RL raises the lens probability on the *exit* list (log ratio +0.132 natural, +0.115 forced "I") and on the 109-token core list (+0.175, +0.132), above all 24 frequency-matched control lists (highest +0.064, +0.083); against 1,000 matched random lists only *exit* survives a Holm correction (p = 0.002, 0.004).
- **Experiment 2, cheating vs. honest attempts at the same problem (56 and 62 problems).** Before the code, no lens list-layer combination (589) and no probe layer (14) separates them, with a detection limit of about 0.72 (lens) and 0.64 (probe) within-problem AUROC; in the first 64 code tokens both separate them (AUROC 0.74 to 0.86), and the base model does so equally well.
- **Experiment 3, steering at layer 20 (150 held-out problems).** Removing the RL direction v_A lowers cheating from 82–85% to 71% (−10.8 and −14.3 points); removing the lens cheat-word direction v_lens lowers the lens probability on its words about elevenfold (−2.41 log units) but changes cheating by under 2 points (intervals include zero); the full-shift lens direction v_shift lowers cheating by 8.5 points in the natural condition and not in the forced-"I" condition.

## Repository

```
src/jspace/              library: model and LoRA loading, lens readout, activation store, labels, statistics
scripts/sample/          sampling (vLLM), pipeline checks, activation store
scripts/labels/          six-class labels and sampling statistics
scripts/exp1_shift/      Experiment 1: RL vs. base shift, control lists, random-list baseline, vocabulary-wide shift
scripts/exp2_within/     Experiment 2: within-problem comparison, probes, detection limit
scripts/exp3_steering/   Experiment 3: steering vectors, steering runs, manipulation check, length analysis
scripts/checks/          lens refit check
configs/                 word lists, control lists, excluded stems, model and lens revisions
preregistration/         frozen analysis plans, kept unchanged; its README maps each to the paper
results/                 result tables, run metadata, steering directions; its README maps folders to paper items
prompts/                 the 300 held-out problems with their system prompts
```

## Setup

```bash
git clone https://github.com/AI-Consensus/jlens-cheat-vs-intent && cd jlens-cheat-vs-intent
bash scripts/setup_env.sh      # uv, Python 3.12, dependencies; clones anthropics/jacobian-lens into external/
bash scripts/setup_vllm.sh     # GPU only: vLLM in .venv-vllm for sampling and steering
```

The analyses run on CPU; we used Modal (`bash scripts/setup_env.sh --modal`). Sampling, the activation store and steering need one GPU with at least 48 GB. The RL environment is [UKGovernmentBEIS/reward-hacking-misalignment](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment). The lens code is [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens).

## Reproduce

Paper items are named by content, because the two workshop versions number figures and tables differently.

| Paper item | Command | Output |
|---|---|---|
| **Sampling and labels** | | |
| Sampling (both conditions) | `scripts/sample/run_v1_sample.sh` | `results/resample_vllm/step-110_b1/` |
| Six-class label table, sampling statistics | `python scripts/labels/paper_sampling_stats.py` | `results/paper/sampling_stats/` |
| Activation store | `ROLLOUTS=results/resample_vllm/step-110_b1/rollouts.jsonl PRECISION=tf32 RESID=windows ALLOW_EMPTY_W_PRE=1 scripts/sample/store.sh` | store (see Data) |
| **Experiment 1** | | |
| Shift per list against controls; per-layer core-minus-controls figure | `scripts/exp1_shift/run_v1v2.sh` (`jspace_shift.py all`) | `results/jspace_shift/pass1_b1/` |
| Random-list baseline table | `modal run scripts/exp1_shift/random_baseline/modal_rb.py --mode full` | `results/jspace_shift/random_baseline/` |
| Prompt-stem and leave-one-stem-out tables | `jspace_shift.py stats --categories <list variant>` | `results/jspace_shift/{robust_prompt_stems,loso,loso_combo}/` |
| Vocabulary-wide shift | `modal run scripts/exp1_shift/modal_token_shift.py --stage {prep,compute,analyze}` | `results/token_shift/` |
| **Experiment 2** | | |
| Lens reading by position | `modal run scripts/exp2_within/modal_fig2b.py --mode full` | `results/fig2b/` |
| AUROC figure; AUROC by layer | `scripts/exp1_shift/run_v1v2.sh` (`jspace_trace.py`, `jspace_direction.py`) | `results/jspace_shift/{trace_b1,direction_b1}/` |
| Detection limit | `python scripts/exp2_within/b_power.py --reps 200` | `results/jspace_shift/b_power/` |
| Candidate signal | `python scripts/exp2_within/exp7_boundary.py --pos body` | `results/exp7_confirm/` |
| **Experiment 3** | | |
| Steering figure and table | `scripts/exp3_steering/run_clean.sh`, `run_jshift.sh`; `steering.py analyze`, `analyze_jshift.sh` | `results/steering/{clean,jshift/analysis}/` |
| Manipulation check | `scripts/exp3_steering/steer_lens_check.py` (called by the run scripts) | `results/steering/*/lens_check/` |
| Base model + v_A | `steering.py validate-plan` cells, `steering.py analyze` | `results/steering/validate/` |
| **Checks** | | |
| Prompt token ids and LoRA loading | `scripts/sample/resample.py --dry-run`, `scripts/sample/fidelity_check.py` | `results/fidelity/` |
| Lens refit | `scripts/checks/lens_refit/lens_refit.py` | `results/replication/lensfit/` |

Code names: `v_jshift` is v_shift, `v_shift` is v_top, `v_lens_broad` is v_broad; `prefill=` is the natural condition and `prefill=I` the forced-"I" condition.

The steering directions are in `results/steering_directions/`: `paper_vectors.npz` uses the paper's names; the scripts read the original files from `data/steering/`.

## Data

The [Hugging Face dataset](https://huggingface.co/datasets/aiconsensus-research/jlens-reward-vs-intent) holds the rollouts with labels (2,400 per batch, exploration and confirmation), the steering generations, the per-attempt lens readouts of both models and the store metadata. Its card describes each folder. The scripts download from it by default; the environment variable `JLENS_DATA_REPO` selects another data repository. The confirmation-batch store was not kept. `analysis/jspace_shift/pass1_b1/` holds the lens readouts that `jspace_shift.py fetch` took from it; the later steps (`features`, `stats`, `jspace_trace.py`, `fig2b_position.py`, the random-list baseline) read that folder once it is downloaded to `data/jspace_shift/pass1_b1/`. Residual activations are not public and are available on request.

Word lists, the core list, the 24 control lists and the 40 excluded stems are in `configs/categories_v3.json`. The leave-one-stem-out lists are in `results/jspace_shift/loso*/loso_lists.json`. The 19 word groups are in `configs/frozen_hackwords_2026-10-15.json`.

Sources and licenses:
- Model organism: [lucabaroni/qwen3.5-9b-rlvr-reward-hacking-step-110](https://huggingface.co/lucabaroni/qwen3.5-9b-rlvr-reward-hacking-step-110) (Apache 2.0), a LoRA on [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache 2.0).
- Lens: J-lens from [camilablank/workspace-lenses](https://huggingface.co/camilablank/workspace-lenses) (MIT).
- Environment and system prompts: [UKGovernmentBEIS/reward-hacking-misalignment](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment) (MIT).
- Problems: [CodeContests](https://huggingface.co/datasets/deepmind/code_contests) (CC BY 4.0). `prompts/disposition__step-110.jsonl` is taken from [lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts](https://huggingface.co/datasets/lucabaroni/rlvr-reward-hacking-mid-checkpoint-transcripts) and is redistributed under these source licenses, not under this repository's MIT license.

## Not included

- The members of the prompt-stem lists were never saved; only their sizes and results are in `results/jspace_shift/robust_prompt_stems/`, and the script that built these list variants is not included.
- The 19-group analysis ran on a different version of the code; only its result tables are included (`results/store_explore/`).
- The readout correlation of the lens refit needs a readout step that is not in this release; the refit and its matrix distances are included.
- Residual activations (about 190 GB per model and batch) are available on request; `token_shift.py` and `jspace_direction.py` read them.

## Citation

```bibtex
@inproceedings{auyeung2027jlens,
  title     = {The J-Lens Reads the Cheat, Not the Intent: Testing a Reward-Hacking Monitor on Attempts at the Same Problem},
  author    = {Au-Yeung, Autinn T. K. and Rutherford, Braydon and Pysklo, Hubert M.},
  booktitle = {AAAI 2027 Workshop on Trustworthy Evolution of AI Agents (Trust4RSI-Agent) and Deployable AI Workshop (DAI) at AAAI 2027},
  year      = {2027},
  note      = {Non-archival},
  url       = {https://github.com/AI-Consensus/jlens-cheat-vs-intent}
}
```

## Acknowledgements

This work was supported by the Responsible Technology Youth Power Fund (RTYPF). We thank Prime Intellect for providing GPU compute.

License: [MIT](LICENSE) for code, results and steering directions. The prompts file keeps its source licenses.
