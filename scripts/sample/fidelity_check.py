#!/usr/bin/env python
"""Gate 1 for any run that loads a lucabaroni adapter: does our model assign the published rollouts
the same per-token logprobs as the sampler that produced them?

Each published rollout stores its prompt ids (prompt.rendered_token_ids), the sampled token ids and
the sampler's logprob of each one (rollout.sampled_logprobs, temperature 1). We teacher-force the
same ids through the model loaded several ways and compare:

  base     base model only (how far off "no adapter" is)
  legacy   the loader before 2026-10-07: PEFT on the original adapter (split q/k/v dropped) merged
           into bf16 weights
  none     converted adapter, unmerged LoRA on the bf16 base (jspace.load default)
  fp32     converted adapter merged into a float32 model
  bf16     converted adapter (complete) merged into the bf16 weights: isolates the bf16 rounding of
           the merge from the dropped q/k/v modules that "legacy" also has (not in the default modes)

    uv run python scripts/sample/fidelity_check.py --adapter step-110 --n 10 --modes base,legacy,none,fp32

Prints, per mode: mean(lp_ours - lp_published) and mean |lp_ours - lp_published| per token, the
worst rollout's mean |difference|, and the fraction of tokens with |difference| > 0.1. The right mode has the smallest mean |difference|, near zero bias,
and is well below base. Writes results/fidelity/<adapter>.json. Takes a few minutes on one GPU.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
log = logging.getLogger("fidelity")


def load(spec, adapter, mode):
    import torch
    import transformers

    kw = dict(dtype=torch.bfloat16, device_map="auto", revision=spec.base_revision)
    hf = transformers.AutoModelForCausalLM.from_pretrained(spec.base_repo, **kw)
    info = {"mode": mode}
    if mode == "base":
        pass
    elif mode == "legacy":
        from peft import PeftModel

        ad = spec.adapter(adapter)
        hf = PeftModel.from_pretrained(hf, ad["repo"], revision=ad.get("revision")).merge_and_unload()
    else:
        from peft import PeftModel

        from jspace.adapters import check_loaded, resolved_adapter

        ad = spec.adapter(adapter)
        path, info = resolved_adapter(ad["repo"], ad.get("revision"))
        if mode == "fp32":
            hf = hf.float()
        hf = PeftModel.from_pretrained(hf, str(path))
        info.update(check_loaded(hf, path), mode=mode)
        hf = hf.merge_and_unload() if mode in ("fp32", "bf16") else hf.get_base_model()
    return hf.eval(), info


def token_logprobs(hf, prompt_ids, gen_ids, chunk=1024):
    """log p(gen_ids[t] | prompt, gen_ids[:t]) at temperature 1, lm_head applied in chunks."""
    import torch

    dev = next(hf.parameters()).device
    ids = torch.tensor([list(prompt_ids) + list(gen_ids)], device=dev)
    with torch.no_grad():
        h = hf.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        P = len(prompt_ids)
        out = []
        for s in range(P - 1, P - 1 + len(gen_ids), chunk):
            e = min(s + chunk, P - 1 + len(gen_ids))
            logits = hf.lm_head(h[s:e]).float()
            lp = torch.log_softmax(logits, -1)
            tgt = ids[0, s + 1:e + 1]
            out.append(lp.gather(1, tgt[:, None])[:, 0].double().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--transcripts", default=None)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=3000, help="skip rollouts longer than this (keeps it fast)")
    ap.add_argument("--modes", default="base,legacy,none,fp32")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    import numpy as np
    import torch

    from jspace.probes import _task_id, load_transcripts
    from jspace.registry import load_registry

    spec = load_registry()[a.model]
    t = spec.raw["transcripts"][a.transcripts or a.adapter]
    rows = [r for r in load_transcripts(t["repo"], t.get("config"), t.get("run_id"))
            if r["prompt"].get("rendered_token_ids") and r["rollout"].get("sampled_logprobs")
            and len(r["rollout"]["sampled_tokens"]) <= a.max_tokens]
    rows = sorted(rows, key=lambda r: _task_id(r))[: a.n]
    log.info("%d published rollouts, %d tokens", len(rows), sum(len(r["rollout"]["sampled_tokens"]) for r in rows))
    res = {}
    for mode in a.modes.split(","):
        t0 = time.time()
        hf, info = load(spec, a.adapter, mode)
        diffs, per = [], []
        for r in rows:
            ro = r["rollout"]
            ours = token_logprobs(hf, r["prompt"]["rendered_token_ids"], ro["sampled_tokens"])
            pub = np.asarray(ro["sampled_logprobs"], dtype=np.float64)[: len(ours)]
            d = ours - pub
            diffs.append(d); per.append(float(np.abs(d).mean()))
        d = np.concatenate(diffs)
        res[mode] = {"bias": float(d.mean()), "mean_abs": float(np.abs(d).mean()), "worst_rollout_mean_abs": max(per),
                     "frac_tokens_abs_gt_0.1": float((np.abs(d) > 0.1).mean()), "n_tokens": int(d.size), "info": info,
                     "seconds": round(time.time() - t0)}
        log.info("%s: bias %+.4f, mean |diff| %.4f, worst rollout %.4f, |diff|>0.1 on %.1f%% of tokens",
                 mode, res[mode]["bias"], res[mode]["mean_abs"], res[mode]["worst_rollout_mean_abs"], 100 * res[mode]["frac_tokens_abs_gt_0.1"])
        del hf
        torch.cuda.empty_cache()
    out = Path(a.out or ROOT / f"results/fidelity/{a.adapter}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"adapter": a.adapter, "rollouts": [_task_id(r) for r in rows], "modes": res}, open(out, "w"), indent=1, default=str)
    print("\nmode      bias      mean|diff|  worst rollout  tokens |diff|>0.1")
    for m, v in res.items():
        print(f"{m:8s} {v['bias']:+.4f}   {v['mean_abs']:.4f}      {v['worst_rollout_mean_abs']:.4f}         {100 * v['frac_tokens_abs_gt_0.1']:.1f}%")
    print(f"\nwrote {out}. Use the mode with the smallest mean |diff|; it should be far below base's.")


if __name__ == "__main__":
    main()
