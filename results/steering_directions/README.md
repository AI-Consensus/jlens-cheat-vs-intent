Layer-20 steering vectors (float32, 4096-d) as `.npz`; each file's `meta` key records its recipe. Paper name = key in the files: v_A = `v_A`, v_lens = `v_lens`, v_broad = `v_lens_broad`, v_top = `v_shift`, v_shift = `v_jshift`, random = `ctrl_random`.
`steering_vectors_jshift.npz` holds every vector of the main steering run (`clean` and `shift` are its inputs; `full` is the earlier run used for the base-model test); `jshift_delta_p.npy` holds the per-token weights of v_shift.
Scripts read these from `data/steering/`: `mkdir -p data && ln -s ../results/steering_directions data/steering`.
