# Results

Small outputs behind each paper item. Folder names are the ones the scripts write to, so they keep the project's internal names; this table gives the paper item for each. Large data (rollouts, lens readouts, steering generations) are on [Hugging Face](https://huggingface.co/datasets/aiconsensus-research/jlens-reward-vs-intent), under the same paths.

| Folder | Paper item |
|---|---|
| `paper/sampling_stats/` | Attempt counts and label classes (Methods, label table) |
| `resample_vllm/step-110_b1/` | Sampling settings and summary of the confirmation batch |
| `fidelity/` | Pipeline checks: prompt token ids and adapter loading |
| `store_logs/2026-10-08_h200/` | Metadata of the exploration-batch activation store |
| `jspace_shift/b1_run/` | Metadata of the confirmation-batch activation store |
| **Experiment 1** | |
| `jspace_shift/pass1_b1/` | RL vs base shift on the cheat lists and the 24 controls (confirmation batch) |
| `jspace_shift/random_baseline/` | Ranking against 1,000 matched random lists |
| `jspace_shift/robust_prompt_stems/` | Check excluding words from the prompt stems |
| `jspace_shift/loso/`, `jspace_shift/loso_combo/` | Leave-one-stem-out check |
| `store_explore/` | 19-group follow-up (exploration batch) |
| `token_shift/` | Vocabulary-wide ranking of the tokens RL raised and lowered |
| **Experiment 2** | |
| `jspace_shift/trace_b1/` | Lens, within-problem AUROC over lists and layers, with permutation bands |
| `jspace_shift/direction_b1/` | Probe, within-problem AUROC by layer |
| `jspace_shift/b_power/` | Detection limit (planted signals) |
| `fig2b/` | Position plot: lens reading along the attempt, cheating vs honest |
| `exp7_confirm/` | Candidate signal just before the code (rejected) |
| **Experiment 3** | |
| `steering_directions/` | The steering vectors; `paper_vectors.npz` uses the paper's names |
| `steering/clean/` | Main steering run: build/test split, cells, lengths, manipulation check |
| `steering/jshift/` | The v_shift run and its manipulation check |
| `steering/validate/` | Earlier run used for adding v_A to the base model |
| `steering/confirm/`, `steering/smoke/` | Problem list and reference outputs used by the run gates |
| **Checks** | |
| `replication/lensfit/` | Lens refit check |
