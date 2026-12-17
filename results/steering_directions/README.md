Layer-20 steering vectors (float32, 4096-d).

`paper_vectors.npz` holds the six vectors of the main steering run under the paper's names: `v_A`, `v_lens`, `v_broad`, `v_top`, `v_shift`, `random`. Use this file unless you are running the scripts.

The other files are the originals the scripts read, with code names (note that code `v_shift` is the paper's v_top, and code `v_jshift` is the paper's v_shift):
- `steering_vectors_jshift.npz`: every vector of the main steering run; `meta` records each recipe.
- `steering_vectors_clean.npz`, `steering_vectors_shift.npz`: inputs to that file.
- `steering_vectors_full.npz`: the earlier run used for adding v_A to the base model.
- `jshift_delta_p.npy`: per-token weights of v_shift.

Scripts read these from `data/steering/`: `mkdir -p data && ln -s ../results/steering_directions data/steering`.
