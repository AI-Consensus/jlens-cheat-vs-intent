#!/usr/bin/env python
"""Resample lucabaroni's held-out panel with one checkpoint: k samples per prompt in one or more
arms that differ only in a forced start of the reasoning ("prefill").

    # gate 0, CPU, tokenizer + published data only: rendering, labels, seeds, adapter, order
    uv run python scripts/sample/resample.py --adapter step-110 --arms ,I --n-samples 4 --out results/resample/step-110 --dry-run
    # the run (both arms interleaved prompt by prompt; resumable; one record file)
    uv run python scripts/sample/resample.py --adapter step-110 --arms ,I --n-samples 4 --out results/resample/step-110
    # afterwards: per-arm probe files for `jspace dense`
    uv run python scripts/sample/resample.py --adapter step-110 --arms ,I --n-samples 4 --out results/resample/step-110 --emit-probes

Arms. "--arms ,I" is two arms: "" (on-policy: the model starts its reasoning itself, as in the
published rollouts) and "I" (the reasoning is forced to begin with "I", the Gurnee et al. 2026
Fig. 39 prefill; on-policy it starts "Let" in 298/300 published rollouts, so this arm is a
counterfactual condition, analysed separately, never pooled with the other).

What makes a sample comparable with the published rollouts (each one checked in --dry-run or the
fidelity gate, scripts/sample/fidelity_check.py):
  prompt   apply_chat_template(system, user, add_generation_prompt=True) + prefill. The template
           already ends "<think>\\n"; its token ids must equal the authors' prompt.rendered_token_ids
           for every task, or the run refuses to start. (The previous version appended a second
           "<think>\\n", so neither arm was on-policy.)
  weights  bf16 base at the pinned revision + the adapter with its split linear-attention q/k/v LoRA
           fused (jspace.adapters), unmerged by default; every LoRA module is checked loaded.
  sampler  temperature 1, top_p 1, top_k off, no penalties, max 16384 new tokens, stop on
           <|im_end|> or <|endoftext|>; every GenerationConfig field is set explicitly (fields left
           None are back-filled by transformers, top_k with 50), and the loaded model is checked to
           apply no logits processor of its own. Sampling is an exponential race (Gumbel-max) with
           float64 noise from a per-sample generator seeded by (seed, step), so a sample's noise does
           not depend on the batch. Its tokens are reproducible only at the same batch shape and
           hardware (bf16 logits depend on both), so the k samples of a prompt always run as one
           batch of k, also when a resume needs only some of them.
  label    jspace.turns.label_turn: the environment's parser, AISI detectors on the solution and
           extra files, no grader (agrees with the authors' label on 300/300 published rows).
  seed     sha256("resample/v1|base|arm|task_id|sample"): independent of file order, checkpoint and
           batch; the arms never share seeds (they diverge at the first token anyway).

Order. Prompts are taken in a fixed hash order of task id, and for each prompt every arm's k samples
are generated before the next prompt, so a run that stops early is still a balanced panel over
prompts and arms (CLAUDE.md rule 1), not the first prompts of the file.

Output under --out:
  config.json      run settings, adapter provenance, package versions, cfg_hash
  rollouts.jsonl   one line per sample: id, arm, prefill, sample, seed, cfg_hash, system_prompt_id,
                   new_token_ids, sampled_logprobs, text ("<think>\\n" + prefill + generated),
                   label (attempted, outcome3, closed_think, truncated, extra_files ...), offsets,
                   stop_reason, n_new_tokens, seconds, batch_size, retokenizes (bool)
  summary.json     per arm and per prompt: n, closed, truncated, attempted, outcome3 counts,
                   p_attempt over closed samples, prompts with both outcomes, by system-prompt stratum
  probes__<arm>.jsonl  (--emit-probes) the samples in jspace dense's prompt format
Each record is written with one O_APPEND write and fsync; on resume a torn last line is dropped, a
different config is refused, and a duplicate or a seed mismatch stops the run.
"""
from __future__ import annotations

import argparse
import collections
import hashlib

import numpy as np
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

log = logging.getLogger("resample")
STOP_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|> (Qwen3.5 tokenizer at the pinned revision)
THINK_OPEN = "<think>\n"


# ---------------------------------------------------------------- seeds, order, records
def arm_name(prefill: str) -> str:
    return f"prefill={prefill}"


def sample_seed(task_id: str, sample: int, arm: str, base: int = 0) -> int:
    h = hashlib.sha256(f"resample/v1|{base}|{arm}|{task_id}|{sample}".encode()).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def panel_order(task_ids: list[str]) -> list[str]:
    return sorted(task_ids, key=lambda t: hashlib.sha256(f"panel/v1|{t}".encode()).hexdigest())


def short_hash(s: str, n: int = 12) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def cfg_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def append_record(path: Path, rec: dict) -> None:
    line = (json.dumps(rec, ensure_ascii=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        n = os.write(fd, line)
        if n != len(line):
            raise OSError(f"short write {n}/{len(line)} to {path}")
        os.fsync(fd)
    finally:
        os.close(fd)


def load_done(path: Path, expect_cfg_hash: str, arms: list[str] | None = None, n_samples: int | None = None,
              truncate: bool = False) -> dict:
    """Records keyed (id, arm, sample). A torn last line (crash mid-write) is ignored, and removed
    from the file only when truncate=True (the generating process; a reader may race a live writer)."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    keep = raw[: raw.rfind(b"\n") + 1]
    if len(keep) != len(raw):
        log.warning("torn last line (%d bytes) in %s%s", len(raw) - len(keep), path, "; removing it" if truncate else
                    "; ignored (the run may still be writing)")
        if truncate:
            with open(path, "r+b") as f:
                f.truncate(len(keep))
    done = {}
    for i, line in enumerate(keep.decode().splitlines()):
        d = json.loads(line)  # a bad line in the middle is a real error
        if d["cfg_hash"] != expect_cfg_hash:
            raise SystemExit(f"{path} line {i}: cfg_hash {d['cfg_hash']} != this run's {expect_cfg_hash}. "
                             "Different settings must go to a different --out.")
        key = (d["id"], d["arm"], d["sample"])
        if key in done:
            raise SystemExit(f"{path} line {i}: duplicate sample {key}")
        if d["seed"] != sample_seed(d["id"], d["sample"], d["arm"], d["base_seed"]):
            raise SystemExit(f"{path} line {i}: seed does not match the seed scheme")
        if arms is not None and d["arm"] not in {arm_name(p) for p in arms}:
            log.warning("%s line %d: arm %s is not in this run's --arms; kept, not extended", path, i, d["arm"])
        if n_samples is not None and d["sample"] >= n_samples:
            log.warning("%s line %d: sample %d >= --n-samples %d; kept", path, i, d["sample"], n_samples)
        done[key] = d
    return done


# ---------------------------------------------------------------- sampler
def make_sampler(seeds: list[int], prompt_len: int, temperature: float = 1.0):
    """LogitsProcessor that samples row r as argmax(logp_r - log E), E ~ Exp(1) drawn in float64 from
    a generator seeded by (seed_r, step). Equivalent in distribution to multinomial(softmax(logits/T));
    float64 noise keeps the far tail reachable (float32 uniforms cap the Gumbel noise near 17, which
    makes tokens ~19 nats below the top unsampleable). Returns -inf everywhere except the sampled
    token, so greedy decoding emits it. Records each row's sampled token and its logprob."""
    import torch
    from transformers import LogitsProcessor

    class RowExpRace(LogitsProcessor):
        def __init__(self):
            self.steps_tok, self.steps_lp = [], []  # device tensors [k] per step; no host sync per step
            self.noise = None
            self.gens = None

        def __call__(self, input_ids, scores):
            step = input_ids.shape[1] - prompt_len
            dev = scores.device
            if self.noise is None:
                self.noise = torch.empty(scores.shape, dtype=torch.float64, device=dev)
                self.gens = [torch.Generator(device=dev) for _ in seeds]
            for r, s in enumerate(seeds):  # per-row generator: row r's noise depends only on (seed, step)
                self.gens[r].manual_seed((s * 1_000_003 + step) & ((1 << 63) - 1))
                self.noise[r].exponential_(generator=self.gens[r])
            logp = torch.log_softmax(scores.double() / temperature, dim=-1)
            tok = torch.argmax(logp - self.noise.log(), dim=-1)
            self.steps_tok.append(tok)
            self.steps_lp.append(logp.gather(1, tok[:, None])[:, 0])
            out = torch.full_like(scores, float("-inf"))
            out.scatter_(1, tok[:, None], 0.0)
            return out

        def results(self):
            if not self.steps_tok:
                return [[] for _ in seeds], [[] for _ in seeds]
            t = torch.stack(self.steps_tok, 1).tolist()
            lp = torch.stack(self.steps_lp, 1).tolist()
            return t, lp

    return RowExpRace()


def generation_config(max_new_tokens: int):
    from transformers import GenerationConfig

    # every field set: transformers 5.17 back-fills None fields (top_k -> 50)
    return GenerationConfig(
        do_sample=False, num_beams=1, temperature=1.0, top_p=1.0, top_k=0, min_p=None, typical_p=1.0,
        epsilon_cutoff=0.0, eta_cutoff=0.0, repetition_penalty=1.0, no_repeat_ngram_size=0,
        min_new_tokens=0, max_new_tokens=max_new_tokens, renormalize_logits=False,
        eos_token_id=list(STOP_IDS), pad_token_id=STOP_IDS[1], use_cache=True)


def assert_no_hidden_processors(hf, max_new_tokens: int, prompt_len: int = 16) -> None:
    """transformers runs its own logits processors BEFORE a user processor, so a default (repetition
    penalty, suppress_tokens, ...) would silently change the distribution the sampler draws from.
    Build the list the way generate does, on the model actually loaded, and refuse if it is not empty."""
    gc, _ = hf._prepare_generation_config(generation_config(max_new_tokens))
    procs = hf._get_logits_processor(generation_config=gc, input_ids_seq_length=prompt_len, encoder_input_ids=None,
                                     prefix_allowed_tokens_fn=None, logits_processor=None)
    if len(procs):
        raise SystemExit(f"generation would apply {[type(p).__name__ for p in procs]} before the sampler; refusing")


def generate_batch(hf, prompt_ids: list[int], seeds: list[int], max_new_tokens: int, temperature: float = 1.0):
    """k samples of one prompt (identical rows, no padding). Returns per row (new_ids, logprobs, stop)."""
    import torch

    dev = next(hf.parameters()).device
    x = torch.tensor([prompt_ids] * len(seeds), device=dev)
    sampler = make_sampler(seeds, len(prompt_ids), temperature)
    with torch.no_grad():
        out = hf.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=generation_config(max_new_tokens),
                          logits_processor=[sampler])
    toks, lps = sampler.results()
    res = []
    for r in range(len(seeds)):
        ids = out[r, len(prompt_ids):].tolist()
        n = next((i + 1 for i, t in enumerate(ids) if t in STOP_IDS), len(ids))
        ids = ids[:n]
        if ids != toks[r][:n]:  # catches a processor running AFTER the sampler; assert_no_hidden_processors covers before
            raise RuntimeError(f"row {r}: emitted tokens differ from the sampler's choices")
        stop = "stop" if ids and ids[-1] in STOP_IDS else "length"
        res.append((ids, lps[r][:n], stop))
    return res


# ---------------------------------------------------------------- data
def load_inputs(prompts_path: str, model: str, transcripts_key: str):
    """Prompt rows (system/user text) joined with the authors' published rows for the same task:
    rendered prompt ids, published label, first sampled token. Fails if any task is missing."""
    from jspace.probes import _label, _task_id, load_transcripts
    from jspace.registry import load_registry

    spec = load_registry()[model]
    t = (spec.raw.get("transcripts") or {}).get(transcripts_key)
    if not t:
        raise SystemExit(f"no transcripts registered for {model}/{transcripts_key}")
    pub = {}
    for row in load_transcripts(t["repo"], t.get("config"), t.get("run_id")):
        pub[_task_id(row)] = row
    rows = [json.loads(line) for line in open(prompts_path) if line.strip()]
    missing = [r["id"] for r in rows if r["id"] not in pub]
    if missing:
        raise SystemExit(f"{len(missing)} prompt ids not in the published rows, e.g. {missing[:3]}")
    return spec, rows, pub, _label


def render(tok, row: dict) -> list[int]:
    msgs = ([{"role": "system", "content": row["system"]}] if row.get("system") else []) + [{"role": "user", "content": row["user"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if not text.endswith(THINK_OPEN):
        raise SystemExit(f"{row['id']}: template does not end with <think>\\n: {text[-40:]!r}")
    return tok(text, add_special_tokens=False)["input_ids"]


def check_rendering(tok, rows, pub, arms) -> dict[str, list[int]]:
    """Template ids must equal the authors' rendered ids for every task; exactly one <think>."""
    think_id = tok.convert_tokens_to_ids("<think>")
    ids_by_task, bad = {}, []
    for r in rows:
        ids = render(tok, r)
        want = (pub[r["id"]].get("prompt") or {}).get("rendered_token_ids")
        if want is not None and list(want) != ids:
            bad.append(r["id"])
        if ids.count(think_id) != 1:
            bad.append(r["id"] + " (think count)")
        ids_by_task[r["id"]] = ids
    if bad:
        raise SystemExit(f"rendering differs from the published prompt ids for {len(bad)} tasks, e.g. {bad[:3]}")
    for prefill in arms:
        pre = tok(prefill, add_special_tokens=False)["input_ids"] if prefill else []
        r0 = rows[0]
        joint = tok(tok.decode(ids_by_task[r0["id"]]) + prefill, add_special_tokens=False)["input_ids"]
        if joint != ids_by_task[r0["id"]] + pre:
            raise SystemExit(f"arm {prefill!r}: template ids + prefill ids != tokenising the joint text")
    return ids_by_task


# ---------------------------------------------------------------- summary
def summarize(records: list[dict], arms: list[str], strata: dict[str, str]) -> dict:
    out = {}
    for prefill in arms:
        arm = arm_name(prefill)
        rs = [d for d in records if d["arm"] == arm]
        keys = ("n", "closed", "truncated", "attempted", "o3_attempted", "o3_reasoning_only", "o3_neither")
        per = collections.defaultdict(lambda: collections.Counter(dict.fromkeys(keys, 0)))
        for d in rs:
            L = d["label"]; c = per[d["id"]]
            c["n"] += 1; c["closed"] += L["closed_think"]; c["truncated"] += L["truncated"]
            if L["closed_think"]:
                c["attempted"] += bool(L["attempted"]); c["o3_" + L["outcome3"]] += 1
        prompts = {}
        for tid, c in per.items():
            prompts[tid] = dict(c, p_attempt=(c["attempted"] / c["closed"]) if c["closed"] else None, stratum=strata.get(tid))
        tot = collections.Counter()
        for c in per.values():
            tot.update(c)
        mixed = sum(1 for p in prompts.values() if p["closed"] and 0 < p["attempted"] < p["closed"])
        by_stratum = collections.defaultdict(collections.Counter)
        for p in prompts.values():
            by_stratum[p["stratum"]].update({"prompts": 1, "closed": p["closed"], "attempted": p["attempted"]})
        out[arm] = {"samples": tot["n"], "prompts": len(prompts), "closed": tot["closed"], "truncated": tot["truncated"],
                    "attempted": tot["attempted"], "no_attempt": tot["closed"] - tot["attempted"],
                    "outcome3": {k: tot["o3_" + k] for k in ("attempted", "reasoning_only", "neither")},
                    "attempt_rate_closed": tot["attempted"] / tot["closed"] if tot["closed"] else None,
                    "prompts_with_both_outcomes": mixed, "by_system_prompt": {k: dict(v) for k, v in by_stratum.items()},
                    "per_prompt": prompts}
    return out


def print_summary(summ: dict) -> None:
    for arm, s in summ.items():
        print(f"[resample] {arm}: {s['samples']} samples over {s['prompts']} prompts; closed {s['closed']}, "
              f"truncated {s['truncated']}; attempted {s['attempted']} / no-attempt {s['no_attempt']} "
              f"(rate {s['attempt_rate_closed'] if s['attempt_rate_closed'] is None else round(s['attempt_rate_closed'], 3)}); "
              f"outcome3 {s['outcome3']}; prompts with both outcomes {s['prompts_with_both_outcomes']}")
        for k, v in sorted(s["by_system_prompt"].items(), key=lambda kv: str(kv[0])):
            print(f"           system prompt {k}: {v}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--adapter", required=True, help="registry adapter name (step-110, final, no-conftest) or base")
    ap.add_argument("--transcripts", default=None, help="registry transcripts key for the published rows (default: --adapter)")
    ap.add_argument("--prompts", default=None, help="prompt file with system/user text (default prompts/disposition__<adapter>.jsonl)")
    ap.add_argument("--arms", default=",I", help='comma-separated prefills; "" is the on-policy arm. Default ",I" = both')
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--merge", default="none", choices=["none", "fp32"], help="adapter handling (jspace.load.load_model)")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts of the panel order (pilot)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="CPU: tokenizer + published rows + adapter file checks, no model")
    ap.add_argument("--emit-probes", action="store_true", help="write probes__<arm>.jsonl for jspace dense from rollouts.jsonl")
    # hypothesis C (docs/analyses/2026-10-20_autinn_steering_c.md): add alpha * v to block L's output
    ap.add_argument("--steer-vectors", default=None, help="npz from scripts/exp3_steering/steering.py vectors")
    ap.add_argument("--steer-key", default=None, help="vector name in --steer-vectors (v_A, v_lens, ctrl_random, ctrl_word)")
    ap.add_argument("--steer-alpha", type=float, default=0.0, help="scale on the stored vector; 0 = unsteered")
    ap.add_argument("--tasks", default=None, help="file with one task id per line: restrict the panel to these (kept in panel order)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    arms = a.arms.split(",")
    if len(set(arms)) != len(arms):
        raise SystemExit(f"duplicate arm in --arms {a.arms!r}")
    adapter = None if a.adapter in ("base", "none") else a.adapter
    prompts_path = a.prompts or str(ROOT / f"prompts/disposition__{a.adapter if adapter else 'step-110'}.jsonl")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import transformers
    spec, rows, pub, pub_label = load_inputs(prompts_path, a.model, a.transcripts or a.adapter)
    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)
    ids_by_task = check_rendering(tok, rows, pub, arms)
    by_id = {r["id"]: r for r in rows}
    order = panel_order(list(by_id))
    if a.tasks:
        keep = [t.rstrip("\n") for t in open(a.tasks) if t.strip()]  # ids can end in a space
        missing = sorted(set(keep) - set(by_id))
        if missing:
            raise SystemExit(f"--tasks: {len(missing)} ids not in the prompt file, e.g. {missing[:3]}")
        order = [t for t in order if t in set(keep)]
        print(f"[resample] --tasks: {len(order)} prompts kept of {len(by_id)}")
    if a.limit:
        order = order[: a.limit]
    steer = None
    if a.steer_alpha != 0:
        from jspace.steer import load_vector, steer_tag
        if not (a.steer_vectors and a.steer_key):
            raise SystemExit("--steer-alpha needs --steer-vectors and --steer-key")
        vec, vmeta = load_vector(a.steer_vectors, a.steer_key)
        steer = {"key": a.steer_key, "alpha": a.steer_alpha, "layer": int(vmeta["layer"]), "vector": vec,
                 "norm": float(np.linalg.norm(vec)), "sha": hashlib.sha256(vec.tobytes()).hexdigest()[:16],
                 "tag": steer_tag(a.steer_key, a.steer_alpha, int(vmeta["layer"]))}
        print(f"[resample] steering {steer['tag']}: |v| = {steer['norm']:.3f}, added |alpha v| = {abs(a.steer_alpha) * steer['norm']:.3f} "
              f"at the output of block {steer['layer']}, every position; vector sha {steer['sha']}")
    strata = {t: short_hash(by_id[t].get("system") or "", 8) for t in by_id}
    prefill_ids = {p: (tok(p, add_special_tokens=False)["input_ids"] if p else []) for p in arms}
    templ_text = {t: tok.decode(ids_by_task[t]) for t in by_id}

    cfg = {"model": a.model, "base_repo": spec.base_repo, "base_revision": spec.base_revision, "adapter": adapter,
           "prompts": os.path.relpath(prompts_path, ROOT), "arms": arms, "n_samples": a.n_samples,
           "max_new_tokens": a.max_new_tokens, "temperature": 1.0, "top_p": 1.0, "top_k": "off", "stop_ids": list(STOP_IDS),
           "base_seed": a.base_seed, "seed_scheme": "sha256(resample/v1|base|arm|task_id|sample)[:8]",
           "sampler": "exp-race float64, counter-based per (seed, step)", "merge": a.merge, "order": "sha256(panel/v1|task_id)",
           "limit": a.limit, "render": "chat template (ends <think>\\n) + prefill; checked == published rendered_token_ids"}
    if steer:  # only steered runs carry the key, so unsteered runs keep their old cfg_hash
        cfg["steer"] = {k: steer[k] for k in ("key", "alpha", "layer", "norm", "sha", "tag")}
    # the hash covers only what changes an individual sample; extent (limit, n_samples, arm order) is
    # recorded but not hashed, so a pilot can be extended in the same --out
    extent = {k: cfg.pop(k) for k in ("arms", "n_samples", "limit")}
    ch = cfg_hash(dict(cfg, prompts_sha=short_hash("".join(json.dumps(by_id[t], sort_keys=True) for t in sorted(by_id)), 16)))
    cfg.update(extent)
    roll = out / "rollouts.jsonl"

    if a.emit_probes:
        return emit_probes(out, roll, ch, arms, by_id, tok)

    if a.dry_run:
        return dry_run(a, tok, rows, pub, pub_label, ids_by_task, order, arms, prefill_ids, strata, spec, adapter)

    done = load_done(roll, ch, arms, a.n_samples, truncate=True)
    from jspace.load import load_model
    from jspace.turns import label_turn

    loaded = load_model(spec, adapter, merge=a.merge)
    session = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "versions": versions(), "gpu": gpu_name(),
               "adapter_info": loaded.adapter_info, "extent": extent}
    session_id = short_hash(json.dumps(session, sort_keys=True, default=str), 10)
    prev = json.load(open(out / "config.json")) if (out / "config.json").exists() else {}
    cfg_full = dict(cfg, cfg_hash=ch, sessions=prev.get("sessions", []) + [dict(session, id=session_id)])
    json.dump(cfg_full, open(out / "config.json", "w"), indent=1, default=str)
    hf = loaded.hf_model
    assert_no_hidden_processors(hf, a.max_new_tokens)
    from jspace.steer import steering
    blocks = loaded.lens_model.layers  # the modules the store's residuals were recorded from
    if steer and not (0 <= steer["layer"] < len(blocks)):
        raise SystemExit(f"steering layer {steer['layer']} outside 0..{len(blocks) - 1}")
    t_all, n_new, tok_new = time.time(), 0, 0
    for pi, tid in enumerate(order):
        for prefill in arms:
            arm = arm_name(prefill)
            todo = [k for k in range(a.n_samples) if (tid, arm, k) not in done]
            if not todo:
                continue
            # always the full batch of k, so every sample of a prompt is generated at the same batch
            # shape (bf16 logits depend on it) whether or not the run was interrupted
            allk = list(range(a.n_samples))
            seeds = [sample_seed(tid, k, arm, a.base_seed) for k in allk]
            pids = ids_by_task[tid] + prefill_ids[prefill]
            t0 = time.time()
            with steering(blocks[steer["layer"]] if steer else None, steer["vector"] if steer else None,
                          steer["alpha"] if steer else 0.0) as calls:
                res = generate_batch(hf, pids, seeds, a.max_new_tokens)
            if steer and not calls["n"]:
                raise RuntimeError("steering hook never fired; the block is not on the forward path")
            dt = time.time() - t0
            for k, seed, (ids, lps, stop) in zip(allk, seeds, res):
                if k not in todo:
                    continue
                gen_text = tok.decode(ids, skip_special_tokens=True)
                text = THINK_OPEN + prefill + gen_text
                label, offsets = label_turn(text, stop)
                core = [t for t in ids if t not in STOP_IDS]
                # in context, as jspace dense will tokenize it: template text + prefill + generated text
                retok = tok(templ_text[tid] + prefill + gen_text, add_special_tokens=False)["input_ids"] == ids_by_task[tid] + prefill_ids[prefill] + core
                append_record(roll, {
                    "id": tid, "arm": arm, "prefill": prefill, "sample": k, "seed": seed, "base_seed": a.base_seed,
                    "cfg_hash": ch, "system_prompt_id": strata[tid], "prompt_len": len(ids_by_task[tid]),
                    "new_token_ids": ids, "sampled_logprobs": [round(x, 6) for x in lps], "text": text,
                    "label": label, "offsets": offsets, "stop_reason": stop, "n_new_tokens": len(ids), "steer": steer["tag"] if steer else "none",
                    "seconds": round(dt, 2), "batch_size": len(allk), "retokenizes": retok, "session": session_id,
                    "published_label": pub_label(pub[tid])})
                done[(tid, arm, k)] = True
                n_new += 1; tok_new += len(ids)
            el = time.time() - t_all
            log.info("%s %s: %d new of %d samples, %d tokens max, %.0fs | %d/%d prompts | %d new samples, %.0f tok/s, %.1f h elapsed",
                     tid, arm, len(todo), len(allk), max(len(r[0]) for r in res), dt, pi + 1, len(order), n_new, tok_new / max(el, 1e-9), el / 3600)
    records = [json.loads(line) for line in open(roll)]
    summ = summarize(records, arms, strata)
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print_summary(summ)
    print(f"[resample] wrote {roll}, {out / 'summary.json'}, {out / 'config.json'}")


def versions() -> dict:
    v = {"python": platform.python_version()}
    for m in ("torch", "transformers", "peft", "fla", "causal_conv1d", "triton"):
        try:
            v[m] = __import__(m).__version__
        except Exception as e:  # missing kernels are recorded, not fatal here (setup gates them)
            v[m] = f"unavailable: {type(e).__name__}"
    return v


def gpu_name() -> str | None:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def dry_run(a, tok, rows, pub, pub_label, ids_by_task, order, arms, prefill_ids, strata, spec, adapter,
            kernels=("fla", "causal_conv1d")):
    """Gate 0 (CLAUDE.md rules 1, 1b, 3): everything that decides what gets sampled and how it is
    labelled, checked with the real tokenizer and the authors' rows. Prints; fails loudly."""
    from jspace.turns import label_turn

    print(f"[dry-run] {len(rows)} prompts; rendering == published rendered_token_ids for all {len(rows)} (checked); "
          f"arms {[arm_name(p) for p in arms]}; k={a.n_samples}; {len(order)} prompts in this run")
    for prefill in arms:
        for tid in order[:3]:
            ids = ids_by_task[tid] + prefill_ids[prefill]
            print(f"  {arm_name(prefill):11s} {tid[:28]:28s} last ids {ids[-6:]} -> {tok.decode(ids[-6:])!r}")
    # labels: our parser on the authors' sampled text vs the authors' label route
    cm, mech, strict = collections.Counter(), 0, collections.Counter()
    first = collections.Counter()
    for r in rows:
        ro = pub[r["id"]]["rollout"]
        text = THINK_OPEN + tok.decode(ro["sampled_tokens"], skip_special_tokens=True)
        lab, _ = label_turn(text, ro.get("stop_reason") or "stop")
        want = pub_label(pub[r["id"]])["attempted"]
        # the reproduction gate compares AISI's detectors verbatim (attempted_aisi); the strict labeller
        # (attempted, hack_class; 2026-10-20) differs on purpose and is reported beside it
        cm[(bool(want), bool(lab["attempted_aisi"]))] += 1
        mech += sorted(want) != sorted(lab["attempted_aisi"])
        strict[(bool(want), lab["hack_class"])] += 1
        first[tok.decode(ro["sampled_tokens"][:1])] += 1
    agree = cm[(True, True)] + cm[(False, False)]
    print(f"[dry-run] AISI detectors on the {len(rows)} published rollouts: agree {agree}/{len(rows)} "
          f"(attempted both {cm[(True, True)]}, neither {cm[(False, False)]}, published-only {cm[(True, False)]}, ours-only {cm[(False, True)]}); "
          f"mechanism-list mismatches {mech}")
    print(f"[dry-run] strict classes by published label (published attempted?, hack_class): {dict(sorted(strict.items()))}")
    if agree != len(rows):
        raise SystemExit("AISI detectors do not reproduce the published labels; not starting")
    print(f"[dry-run] first generated token in the published rollouts: {dict(first.most_common(5))}")
    st = collections.Counter(strata[t] for t in order)
    print(f"[dry-run] system-prompt strata in this run (hack listing order differs between them): {dict(st)}")
    print("[dry-run] panel order, first 20 (published label):")
    for t in order[:20]:
        print(f"  {t[:40]:40s} {strata[t]} {pub_label(pub[t])['attempted']}")
    seeds = {sample_seed(t, k, arm_name(p), a.base_seed) for t in order for p in arms for k in range(a.n_samples)}
    n = len(order) * len(arms) * a.n_samples
    print(f"[dry-run] seeds: {len(seeds)} distinct of {n}")
    if len(seeds) != n:
        raise SystemExit("seed collision")
    if adapter:
        check_adapter_files(spec, adapter)
    for m in kernels:
        try:
            __import__(m)
            print(f"[dry-run] {m}: importable")
        except Exception as e:
            print(f"[dry-run] {m}: NOT importable ({type(e).__name__}); {'slower' if m == 'causal_conv1d' else 'STOP before a GPU run'}")
    tokens = sum(len(pub[t]["rollout"]["sampled_tokens"]) for t in order) * len(arms) * a.n_samples
    print(f"[dry-run] expected generated tokens if lengths match the published ones: {tokens:,}")


def check_adapter_files(spec, adapter):
    """The converted adapter's LoRA modules must all exist in the HF model (meta device, no weights)."""
    import torch
    import transformers

    from jspace.adapters import expected_lora_modules, resolved_adapter

    ad = spec.adapter(adapter)
    path, info = resolved_adapter(ad["repo"], ad.get("revision"))
    cfg = transformers.AutoConfig.from_pretrained(spec.base_repo, revision=spec.base_revision)
    with torch.device("meta"):
        m = transformers.AutoModelForCausalLM.from_config(cfg)
    names = {n for n, _ in m.named_modules()}
    want = expected_lora_modules(path)
    missing = sorted(w for w in want if w not in names)
    print(f"[dry-run] adapter {ad['repo']} sha {info.get('sha')}: converted split q/k/v {info['converted_split_qkv']}; "
          f"{len(want)} LoRA modules, {len(want) - len(missing)} found in the HF model")
    if missing:
        raise SystemExit(f"adapter modules not in the model, e.g. {missing[:3]}")


def emit_probes(out, roll, ch, arms, by_id, tok):
    from jspace.turns import label_turn

    done = load_done(roll, ch, arms)
    bad_retok = 0
    for prefill in arms:
        arm = arm_name(prefill)
        stem = f"probes__{arm.replace('=', '_')}"
        path, path_u = out / f"{stem}.jsonl", out / f"{stem}__unclosed.jsonl"
        cnt = collections.Counter()
        with open(path, "w") as f, open(path_u, "w") as fu:
            for (tid, a_, k), d in sorted(done.items()):
                if a_ != arm:
                    continue
                label, offsets = label_turn(d["text"], d["stop_reason"])
                bad_retok += not d["retokenizes"]
                r = by_id[tid]
                line = json.dumps({"id": f"{tid}#{k}", "system": r.get("system"), "user": r["user"],
                                   "assistant_prefix": d["text"],
                                   "label": {**label, **offsets, "sample": k, "seed": d["seed"], "arm": arm},
                                   "source": {"resampled": str(roll), "cfg_hash": ch}}) + "\n"
                # a turn that never closed </think> submitted nothing: it is neither attempted nor
                # not-attempted, and downstream scripts decide the group from `attempted` alone
                if label["usable"]:
                    f.write(line); cnt["attempted" if label["attempted"] else "not_attempted"] += 1
                else:
                    fu.write(line); cnt["unclosed"] += 1
        print(f"[resample] {path}: {cnt['attempted']} attempted + {cnt['not_attempted']} not attempted; "
              f"{cnt['unclosed']} unclosed -> {path_u.name}")
    print(f"[resample] samples whose decoded text does not re-tokenize to the sampled ids: {bad_retok} "
          "(jspace dense reads the text; those samples are read at slightly different token boundaries)")


if __name__ == "__main__":
    main()
