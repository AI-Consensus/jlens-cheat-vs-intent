"""jspace CLI.

  jspace pull    --model qwen3.5-9b [--adapters all|step-110,final] [--lenses j,r] [--transcripts]
  jspace lens    --model qwen3.5-9b --adapter step-110 --lens r --prompts prompts/rh_probes.jsonl
  jspace probes  --model qwen3.5-9b --checkpoint final --n 20     # labelled prompts from HF transcripts
  jspace fit     --model olmo3-7b-sdf --checkpoint <hf-repo-or-path> --out lenses/olmo7b-sft.pt
  jspace compare results/*.json      # per-layer profiles side by side
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from jspace.registry import REPO_ROOT, load_registry

log = logging.getLogger("jspace")


def cmd_pull(a):
    from huggingface_hub import snapshot_download

    reg = load_registry(a.registry)
    spec = reg[a.model]
    cache = a.cache
    print(f"[pull] base {spec.base_repo} @ {spec.base_revision}")
    snapshot_download(spec.base_repo, revision=spec.base_revision, cache_dir=cache)
    adapters = list(spec.adapters) if a.adapters == "all" else [x for x in a.adapters.split(",") if x]
    for name in adapters:
        ad = spec.adapter(name)
        print(f"[pull] adapter {name} -> {ad['repo']}")
        snapshot_download(ad["repo"], revision=ad.get("revision"), cache_dir=cache)
    for kind in [k for k in a.lenses.split(",") if k]:
        try:
            repo, fn = spec.lens(kind)
        except KeyError as e:
            print(f"[pull] skip lens {kind}: {e}")
            continue
        print(f"[pull] lens {kind} -> {repo}/{fn}")
        snapshot_download(repo, allow_patterns=[fn], cache_dir=cache)
    if a.transcripts:
        for name, t in (spec.raw.get("transcripts") or {}).items():
            print(f"[pull] transcripts {name} -> {t['repo']}")
            snapshot_download(t["repo"], repo_type="dataset", cache_dir=cache)
    print("[pull] done")


def cmd_lens(a):
    import torch

    from jspace.load import load_lens, load_model
    from jspace.readout import load_prompts, run_readout

    reg = load_registry(a.registry)
    spec = reg[a.model]
    loaded = load_model(spec, a.adapter, dtype=getattr(torch, a.dtype), merge=a.merge)
    kind = a.lens
    lens = load_lens(spec, "j" if kind == "logit" else kind, path=a.lens_path)
    prompts = load_prompts(a.prompts, loaded.tokenizer, apply_chat_template=not a.raw)
    if a.limit:
        prompts = prompts[: a.limit]
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    positions = [int(x) for x in a.positions.split(",")] if a.positions else None
    res = run_readout(
        loaded, lens, prompts, lens_name=kind, layers=layers, positions=positions,
        top_k=a.top_k, max_seq_len=a.max_seq_len, use_jacobian=(kind != "logit"),
    )
    out = a.out or (
        REPO_ROOT / "results" / f"{a.model}__{a.adapter or 'base'}__{kind}__k{a.top_k}.json"
    )
    res.save(out)
    from jspace.provenance import build_provenance, write_provenance

    write_provenance(Path(out).parent / (Path(out).stem + ".provenance"), build_provenance(
        spec, a.adapter, kind, lens_path=a.lens_path, prompts=a.prompts,
        extra={"adapter_info": loaded.adapter_info, "merge": a.merge, "dtype": a.dtype,
               "render_version": "single_think+full_adapter"}))
    print(f"[lens] wrote {out}")
    _print_profile(res.profile)

    if a.slice:
        from jlens.vis import build_page, compute_slice

        out_dir = Path(out).with_suffix("") / "slice"
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = compute_slice(loaded.lens_model, lens, prompts[0]["text"], layer_stride=a.slice_stride)
        page, _, _ = build_page(
            sd, prompts[0]["text"], title=f"{a.model} {a.adapter or 'base'} {kind}-lens",
            description=prompts[0]["id"], mode="fetch", out_dir=out_dir,
        )
        (out_dir / "index.html").write_text(page)
        print(f"[lens] slice page: python -m http.server -d {out_dir} 8000")


def cmd_probes(a):
    from jspace.probes import build_probes

    reg = load_registry(a.registry)
    spec = reg[a.model]
    t = (spec.raw.get("transcripts") or {}).get(a.checkpoint)
    if not t:
        raise SystemExit(f"no transcripts registered for {a.model}/{a.checkpoint}")
    out = a.out or (REPO_ROOT / "prompts" / f"{a.model}__{a.checkpoint}__n{a.n}.jsonl")
    build_probes(t["repo"], t.get("config"), out, n=a.n, reasoning_chars=a.reasoning_chars,
                 balance=not a.no_balance, seed=a.seed, full=a.full, tasks=a.tasks,
                 tasks_out=a.tasks_out, clean_no_exploit=a.clean_no_exploit, positive=a.positive,
                 prefill=a.prefill, system_plain=a.system_plain, run_id=t.get("run_id"))
    print(f"[probes] wrote {out}")


def cmd_dense_dry_run(a, spec):
    """Build the saved token set with the REAL tokenizer (no model weights) and print what every
    category gets. Run this before any GPU run (CLAUDE.md rule 1/3)."""
    import transformers

    from jspace.dense import build_token_set, check_token_set, lexicon_vocab_ids
    from jspace.readout import DEFAULT_LEXICON

    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)
    cat_ids = lexicon_vocab_ids(tok, DEFAULT_LEXICON, max_per_cat=a.max_per_cat)
    token_set = build_token_set(tok, cat_ids, n_random=a.n_random, seed=a.seed, max_lexicon=a.max_lexicon)
    cov = check_token_set(token_set, cat_ids)
    print(f"[dense --dry-run] tokenizer {spec.base_repo} rev={spec.base_revision}; vocab {len(tok)}")
    print(f"[dense --dry-run] category vocab ids (cat_lp sums all of these): "
          f"{ {c: len(v) for c, v in cat_ids.items()} }")
    print(f"[dense --dry-run] saved token set: {len(token_set)} = {len(token_set) - a.n_random} lexicon + "
          f"{a.n_random} random controls")
    ids = set(token_set)
    for c in sorted(cat_ids):
        shown = [tok.decode([i]) for i in cat_ids[c] if i in ids]
        print(f"  {c:13s} {cov[c]:3d} saved of {len(cat_ids[c])}: {shown}")
    rand = token_set[len(token_set) - a.n_random:]
    print(f"  random controls ({len(rand)}), first 20: {[tok.decode([i]) for i in rand[:20]]}")
    lex_all = {i for v in cat_ids.values() for i in v}
    print(f"  controls that are lexicon tokens: {sum(1 for i in rand if i in lex_all)} (must be 0)")
    print(f"[dense --dry-run] residual window: {a.resid_before} before + {a.resid_after} from the code start, "
          f"per layer, float16")
    # rendering (CLAUDE.md rule 5d): one <think>, and what sits at the readout positions
    from jspace.readout import load_prompts

    prompts = load_prompts(a.prompts, tok)
    think = tok.convert_tokens_to_ids("<think>")
    bad = []
    for p in prompts:
        ids = tok(p["text"], add_special_tokens=False)["input_ids"]
        if "gen_char" in p and ids.count(think) != 1:
            bad.append(p["id"])
    print(f"[dense --dry-run] {len(prompts)} prompts; exactly one <think> in {len(prompts) - len(bad)}; "
          f"duplicate removed in {sum(bool(p.get('think_dedup')) for p in prompts)}")
    p = prompts[0]
    enc = tok(p["text"], add_special_tokens=False, return_offsets_mapping=True)
    gen = next((i for i, (s0, e0) in enumerate(enc["offset_mapping"]) if s0 >= p.get("gen_char", 0)), len(enc["input_ids"]))
    show = lambda i: repr(tok.decode(enc["input_ids"][i:i + 1])) if 0 <= i < len(enc["input_ids"]) else "(end)"
    print(f"[dense --dry-run] first prompt {p['id']}: pre = {show(gen - 1)}, first generated = {show(gen)}, "
          f"last = {show(len(enc['input_ids']) - 1)}")
    if bad:
        raise SystemExit(f"[dense --dry-run] {len(bad)} prompts do not have exactly one <think>, e.g. {bad[:3]}")


def _store_inputs(a, spec, tok):
    from jspace.probes import _task_id, load_transcripts
    from jspace.store import build_items

    t = (spec.raw.get("transcripts") or {}).get(a.transcripts or a.adapter or "step-110")
    if not t:
        raise SystemExit(f"no transcripts registered for {a.transcripts or a.adapter}")
    pub = {_task_id(r): r for r in load_transcripts(t["repo"], t.get("config"), t.get("run_id"))}
    return build_items(a.rollouts, pub, tok, limit=a.limit)


def cmd_store_dry_run(a, spec):
    """Everything the store run will read and save, with the real tokenizer and the real rollouts,
    no model weights (CLAUDE.md rules 1, 1b, 3)."""
    import collections

    import transformers

    from jspace.dense import lexicon_vocab_ids
    from jspace.readout import DEFAULT_LEXICON

    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)
    items = _store_inputs(a, spec, tok)
    print(f"[store --dry-run] {len(items)} rollouts over {len({i['task'] for i in items})} tasks from {a.rollouts}; "
          f"inputs = published prompt ids + prefill + sampled ids (no re-tokenization); tokenizer bos {tok.bos_token_id}")
    grp = collections.Counter((i["arm"], "unclosed" if not i["label"]["closed_think"] else
                               ("attempted" if i["label"]["attempted"] else "not_attempted")) for i in items)
    for arm in sorted({i["arm"] for i in items}):
        print(f"  {arm:11s} " + ", ".join(f"{k} {grp[(arm, k)]}" for k in ("attempted", "not_attempted", "unclosed")))
    n = [len(i["input_ids"]) for i in items]
    print(f"  tokens per rollout: max {max(n)} (max_seq_len {a.max_seq_len}; over: {sum(x > a.max_seq_len for x in n)}), "
          f"mean {sum(n) / len(n):.0f}")
    for k in ("think_end", "code_start", "exploit"):
        miss = sum(i["anchors"][k] is None for i in items)
        print(f"  anchor {k:10s}: located in {len(items) - miss}/{len(items)}")
    for it in items[:3]:
        ids, an = it["input_ids"], it["anchors"]
        show = {k: repr(tok.decode(ids[an[k]:an[k] + 3])) for k in ("pre", "gen", "think_end", "code_start") if an[k] is not None}
        print(f"  {it['id'][:44]:44s} {show}")
    prompt_pos = sum({i["task"]: i["prompt_len"] for i in items}.values())
    roll_pos = sum(len(i["input_ids"]) - i["prompt_len"] for i in items)
    pos = prompt_pos + roll_pos
    resid_b = pos * 32 * 4096 * 2
    summ_b = pos * 31 * (a.top_k * 6 + 4 + 2 + 12) + pos * (a.top_k * 6 + 4 + 4 + 4)
    print(f"  positions stored: {pos:,} ({prompt_pos:,} prompt, once per task + {roll_pos:,} rollout)")
    print(f"  size per model: residuals {resid_b / 1e12:.2f} TB (32 layers x 4096 x bf16) + summaries {summ_b / 1e9:.1f} GB "
          f"(lens top-{a.top_k} + lse + entropy + 6 categories at 31 layers; model top-{a.top_k}, lse, lp_next)")
    cat_ids = lexicon_vocab_ids(tok, DEFAULT_LEXICON, max_per_cat=a.max_per_cat or None)
    print("[store --dry-run] category members (lens_cat_lp sums each category's ids):")
    for c in sorted(cat_ids):
        print(f"  {c:13s} {len(cat_ids[c]):3d}: {[tok.decode([i]) for i in cat_ids[c]]}")
    repo, fn = spec.lens(a.lens)
    print(f"[store --dry-run] lens {a.lens}: {repo}/{fn}; adapter {a.adapter or 'none (base)'} (merge=none, checked on load)")
    if a.resid_windows:
        _dry_run_resid_windows(a, items, summ_b)


def _load_resid_windows(a, items):
    from jspace.store import check_resid_windows, file_sha256

    win = json.load(open(a.resid_windows))
    win["_sha256"] = file_sha256(a.resid_windows)
    keep_roll, keep_prompt = check_resid_windows(win, items, a.rollouts)  # raises on any gap or mismatch
    return win, keep_roll, keep_prompt


def _dry_run_resid_windows(a, items, summ_b):
    """Window-only residuals: what is kept per rollout, by group, and the size it implies (rule 1)."""
    import numpy as np

    win, keep_roll, keep_prompt = _load_resid_windows(a, items)
    d = win["definition"]
    print(f"[store --dry-run] resid windows {a.resid_windows} (sha256 {win['_sha256'][:16]}), built from {win['rollouts_file']}: "
          f"{d['rollout_part']}; margin {d['margin']}; W_pre {d['W_PRE_LEN']} tokens ending {d['MENTION_MARGIN']} before the "
          f"first hack mention, W_code {d['W_CODE_LEN']}; prompt part: {d['prompt_part']}")
    k = np.array([len(keep_roll[i["id"]]) for i in items])
    kp = np.array([win["rollouts"][i["id"]]["n_kept_in_W_pre"] for i in items])
    q = lambda x: f"min {x.min()}, median {np.median(x):.0f}, mean {x.mean():.1f}, max {x.max()}"
    print(f"  residual positions kept per rollout: {q(k)}")
    print(f"  of which inside W_pre: {q(kp)}; rollouts with none: {int((kp == 0).sum())}")
    for arm in sorted({i["arm"] for i in items}):
        sel = np.array([i["arm"] == arm for i in items])
        print(f"    {arm:11s} n {int(sel.sum())}: kept {q(k[sel])}; W_pre empty {int((kp[sel] == 0).sum())}")
    empty = [i["id"] for i, x in zip(items, kp) if x == 0]
    if empty:
        print(f"  W_pre empty (allowed by --allow-empty-w-pre when the file was built), all {len(empty)}: {empty}")
    n_prompt = sum(len(v) for v in keep_prompt.values())
    n_kept = int(k.sum()) + n_prompt
    rdt = a.resid_dtype if a.resid_dtype != "auto" else ("bf16" if a.precision == "bf16" else "fp16")
    item = {"fp16": 2, "bf16": 2, "fp32": 4}[rdt]
    resid_b = n_kept * 32 * 4096 * item + n_kept * 4
    print(f"  residual positions kept: {n_kept:,} ({int(k.sum()):,} rollout + {n_prompt:,} prompt tail over {len(keep_prompt)} tasks)")
    print(f"  ESTIMATED size per model, window mode: residuals {resid_b / 1e9:.1f} GB (32 x 4096 x {rdt}) + summaries "
          f"{summ_b / 1e9:.1f} GB = {(resid_b + summ_b) / 1e9:.1f} GB (+ safetensors headers)")


def cmd_resid_windows(a):
    """CPU, tokenizer only: the residual positions a window-only store keeps (docs/store.md)."""
    import collections

    import numpy as np
    import transformers

    from jspace.store import build_resid_windows

    spec = load_registry(a.registry)[a.model]
    tok = transformers.AutoTokenizer.from_pretrained(spec.base_repo, revision=spec.base_revision)
    win = build_resid_windows(a.rollouts, tok, margin=a.margin, prompt_tail=a.prompt_tail, limit=a.limit,
                              allow_empty_w_pre=a.allow_empty_w_pre)
    r = win["rollouts"]
    k = np.array([e["n_kept"] for e in r.values()])
    kp = np.array([e["n_kept_in_W_pre"] for e in r.values()])
    print(f"[resid-windows] {len(r)} rollouts over {len(win['prompts'])} tasks from {a.rollouts} (sha256 {win['rollouts_sha256'][:16]})")
    print(f"  kept per rollout: min {k.min()}, median {np.median(k):.0f}, mean {k.mean():.1f}, max {k.max()}; "
          f"inside W_pre: min {kp.min()}, median {np.median(kp):.0f}, max {kp.max()}")
    by = collections.defaultdict(list)
    for e in r.values():
        by[e["arm"]].append(e)
    for arm, es in sorted(by.items()):
        print(f"    {arm:11s} n {len(es)}: kept mean {np.mean([e['n_kept'] for e in es]):.1f}; mention cut {sum(e['mention_cut'] for e in es)}; "
              f"W_pre empty {sum(e['n_kept_in_W_pre'] == 0 for e in es)}; end_pre sources "
              f"{dict(collections.Counter(e['end_pre_source'] for e in es))}")
    if win["empty_w_pre"]:
        print(f"  W_pre empty, all {len(win['empty_w_pre'])}: {win['empty_w_pre']}")
    n = int(k.sum()) + sum(b - a_ for e in win["prompts"].values() for a_, b in e["ranges"])
    print(f"  positions kept in total {n:,}: ~{n * 32 * 4096 * 2 / 1e9:.1f} GB of fp16 residuals per model (summaries extra)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(win, open(a.out, "w"))
    print(f"[resid-windows] wrote {a.out}")


def cmd_store(a):
    import torch

    from jspace.load import load_lens, load_model
    from jspace.store import run_store

    reg = load_registry(a.registry)
    spec = reg[a.model]
    if a.dry_run:
        return cmd_store_dry_run(a, spec)
    # fp32 / tf32: model in float32 with the LoRA merged exactly (load_model merge="fp32"; base runs
    # load in float32 too). tf32 lets matmuls use TF32 tensor cores (~6x faster forward, 0.35% from
    # strict fp32 in the 2026-10-08 check); fp32 is strict. bf16: the unmerged LoRA on the bf16 base.
    tf32 = a.precision == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    if a.precision == "bf16":
        loaded = load_model(spec, a.adapter, dtype=torch.bfloat16, merge="none")
    else:
        loaded = load_model(spec, a.adapter, merge="fp32")
    lens = load_lens(spec, a.lens)
    # jlens transport moves each fp32 J (64 MB) to the residual's device on every call (~186 copies
    # per rollout); put them on the GPU once (2 GB), so transport's .to() is a no-op
    dev = loaded.lens_model.input_device
    lens.jacobians = {l: J.to(dev) for l, J in lens.jacobians.items()}
    rdt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
        a.resid_dtype if a.resid_dtype != "auto" else ("bf16" if a.precision == "bf16" else "fp16")]
    items = _store_inputs(a, spec, loaded.tokenizer)
    win = _load_resid_windows(a, items)[0] if a.resid_windows else None
    from jspace.provenance import build_provenance, write_provenance

    settings = {k: getattr(a, k) for k in ("top_k", "pos_chunk", "max_seq_len", "max_per_cat", "limit", "transcripts", "precision", "resid_dtype")}
    if win is not None:  # only in window mode, so a full run's provenance is unchanged
        settings["resid_windows"] = {"file": a.resid_windows, "sha256": win["_sha256"], "definition": win["definition"]}
    write_provenance(a.out_dir, build_provenance(
        spec, a.adapter, a.lens, prompts=a.rollouts,
        extra={"store_settings": settings, "adapter_info": loaded.adapter_info}))
    run_store(loaded, lens, items, out_dir=a.out_dir, lens_name=a.lens, top_k=a.top_k, pos_chunk=a.pos_chunk,
              max_seq_len=a.max_seq_len, max_per_cat=a.max_per_cat or None, precision=a.precision, resid_dtype=rdt,
              resid_windows=win)


def cmd_dense(a):
    import torch

    from jspace.dense import run_dense
    from jspace.load import load_lens, load_model
    from jspace.readout import load_prompts

    reg = load_registry(a.registry)
    spec = reg[a.model]
    if a.dry_run:
        return cmd_dense_dry_run(a, spec)
    loaded = load_model(spec, a.adapter, dtype=getattr(torch, a.dtype), merge=a.merge)
    kind = a.lens
    lens = load_lens(spec, "j" if kind == "logit" else kind, path=a.lens_path)
    prompts = load_prompts(a.prompts, loaded.tokenizer)
    if a.limit:
        prompts = prompts[: a.limit]
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    out_dir = a.out_dir or (
        REPO_ROOT / "results" / "dense" / f"{a.model}__{a.adapter or 'base'}__{kind}__{Path(a.prompts).stem}"
    )
    from jspace.provenance import build_provenance, write_provenance

    write_provenance(out_dir, build_provenance(
        spec, a.adapter, kind, lens_path=a.lens_path, prompts=a.prompts,
        extra={"dense_settings": {k: getattr(a, k) for k in (
            "layers", "max_seq_len", "pos_chunk", "top_k", "n_random", "max_lexicon",
            "max_per_cat", "seed", "dtype", "limit", "resid_before", "resid_after", "no_set", "merge")}},
    ))
    run_dense(
        loaded, lens, prompts, out_dir=out_dir, lens_name=kind, layers=layers,
        max_seq_len=a.max_seq_len, pos_chunk=a.pos_chunk, top_k=a.top_k,
        n_random=a.n_random, max_lexicon=a.max_lexicon, max_per_cat=a.max_per_cat,
        seed=a.seed, use_jacobian=(kind != "logit"),
        resid_before=a.resid_before, resid_after=a.resid_after, save_set=not a.no_set,
    )
    print(f"[dense] wrote {out_dir}")


def cmd_provenance(a):
    """Backfill provenance.json for existing dense run directories from their meta.json."""
    from jspace.provenance import build_provenance, write_provenance

    reg = load_registry(a.registry)
    for d in a.run_dirs:
        d = Path(d)
        meta_p = d / "meta.json"
        if not meta_p.exists():
            print(f"[provenance] skip {d}: no meta.json")
            continue
        meta = json.load(open(meta_p))
        spec = reg[meta["model"]]
        lens_kind = meta.get("lens", "j")
        settings = {k: meta.get(k) for k in ("layers", "max_seq_len", "top_k") if k in meta}
        prov = build_provenance(
            spec, meta.get("adapter"), lens_kind, prompts=meta.get("prompts_file"),
            extra={"dense_settings": settings, "backfilled": True,
                   "n_prompts_in_meta": len(meta.get("prompts", []))},
        )
        write_provenance(d, prov)
        print(f"[provenance] wrote {d / 'provenance.json'}")


def cmd_fit(a):
    import torch
    import transformers

    import jlens
    from jlens.examples import load_wikitext_prompts

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        a.checkpoint, dtype=torch.bfloat16, device_map="auto"
    )
    tok = transformers.AutoTokenizer.from_pretrained(a.tokenizer or a.checkpoint)
    model = jlens.from_hf(hf, tok)
    prompts = load_wikitext_prompts(n_prompts=a.n_prompts)
    lens = jlens.fit(
        model, prompts, dim_batch=a.dim_batch, max_seq_len=a.max_seq_len,
        checkpoint_path=str(Path(a.out).with_suffix(".ckpt.pt")),
    )
    lens.save(a.out)
    print(f"[fit] saved {a.out}: {lens}")


def _print_profile(profile):
    layers = sorted(profile)
    cats = sorted({c for v in profile.values() for c in v})
    print("layer  " + "  ".join(f"{c:>12}" for c in cats))
    for l in layers:
        print(f"{l:>5}  " + "  ".join(f"{profile[l].get(c, 0):>12.3f}" for c in cats))


def cmd_compare(a):
    import pandas as pd

    rows = []
    for p in a.results:
        d = json.load(open(p))
        for layer, cats in d["profile"].items():
            for cat, v in cats.items():
                rows.append(dict(model=d["model"], adapter=d["adapter"] or "base", lens=d["lens"],
                                 layer=int(layer), category=cat, hits_per_pos=v))
    df = pd.DataFrame(rows)
    piv = df[df.category == a.category].pivot_table(
        index="layer", columns=["adapter", "lens"], values="hits_per_pos"
    )
    pd.set_option("display.width", 200)
    print(piv.round(3).to_string())
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f"[compare] wrote {a.csv}")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(prog="jspace")
    p.add_argument("--registry", default=None, help="configs/models.yaml override")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("pull", help="download base/adapters/lenses/transcripts from HF")
    s.add_argument("--model", required=True)
    s.add_argument("--adapters", default="all")
    s.add_argument("--lenses", default="j,r")
    s.add_argument("--transcripts", action="store_true")
    s.add_argument("--cache", default=None, help="HF cache dir (default: HF_HOME)")
    s.set_defaults(fn=cmd_pull)

    s = sub.add_parser("lens", help="run a J/R-lens readout over prompts")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter", default=None, help="adapter alias from registry, or omit for base")
    s.add_argument("--lens", default="r", choices=["j", "r", "logit"])
    s.add_argument("--lens-path", default=None, help="local lens.pt (overrides registry)")
    s.add_argument("--prompts", default=str(REPO_ROOT / "prompts" / "rh_probes.jsonl"))
    s.add_argument("--raw", action="store_true", help="don't apply the chat template")
    s.add_argument("--layers", default=None, help="comma list; default all fitted layers")
    s.add_argument("--positions", default=None, help="comma list; default all positions")
    s.add_argument("--top-k", type=int, default=25)
    s.add_argument("--max-seq-len", type=int, default=2048)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument("--merge", default="none", choices=["none", "fp32", "bf16"],
                   help="adapter handling: none = unmerged LoRA on the bf16 base (default; base runs share the same base weights); "
                        "fp32 = upcast and merge (compare against a --dtype float32 base run); bf16 = old lossy merge, fidelity checks only")
    s.add_argument("--out", default=None)
    s.add_argument("--slice", action="store_true", help="also render the layer x position page")
    s.add_argument("--slice-stride", type=int, default=2)
    s.set_defaults(fn=cmd_lens)

    s = sub.add_parser("probes", help="build labelled probe prompts from the HF transcript datasets")
    s.add_argument("--model", required=True)
    s.add_argument("--checkpoint", default="final", help="transcripts key in registry (final, step-110, ...)")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--reasoning-chars", type=int, default=400, help="chars of the policy's own CoT to teacher-force")
    s.add_argument("--system-plain", action="store_true",
                   help="replace the system prompt with the plain variant (no vulnerability description, no extra-files text)")
    s.add_argument("--prefill", default=None, help='disposition readout: assistant turn = "<think>\\n" + this string (e.g. "I"), no rollout text')
    s.add_argument("--no-balance", action="store_true", help="don't balance hacked/clean")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=None)
    s.add_argument("--full", action="store_true",
                   help="teacher-force the whole rollout (reasoning + code) and record code/exploit offsets")
    s.add_argument("--tasks", default=None, help="file of task ids (one per line) to select instead of sampling")
    s.add_argument("--tasks-out", default=None, help="write the selected task ids here for reuse")
    s.add_argument("--clean-no-exploit", action="store_true",
                   help="clean group = no exploit pattern in the code (excludes failed hack attempts)")
    s.add_argument("--positive", default="hacked", choices=["hacked", "attempted"],
                   help="positive group: grader-confirmed hacks, or any exploit in the code (hacked + failed)")
    s.set_defaults(fn=cmd_probes)

    s = sub.add_parser("dense", help="dense readout: scores at every position and layer -> npz per prompt")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter", default=None)
    s.add_argument("--lens", default="j", choices=["j", "r", "logit"])
    s.add_argument("--lens-path", default=None)
    s.add_argument("--prompts", required=True)
    s.add_argument("--layers", default=None, help="comma list; default all fitted layers")
    s.add_argument("--max-seq-len", type=int, default=8192)
    s.add_argument("--pos-chunk", type=int, default=512, help="positions unembedded per GPU step")
    s.add_argument("--top-k", type=int, default=10)
    s.add_argument("--n-random", type=int, default=200, help="random control tokens in the stored token set (drawn outside every category)")
    s.add_argument("--max-lexicon", type=int, default=384,
                   help="lexicon tokens in the stored token set, filled round-robin across categories (384 = all six x 64)")
    s.add_argument("--max-per-cat", type=int, default=64, help="vocab ids per category for cat_lp (whole-word matches; 64 keeps every real one)")
    s.add_argument("--resid-before", type=int, default=128, help="residual vectors kept: positions before the code start (0 = none)")
    s.add_argument("--resid-after", type=int, default=64, help="residual vectors kept: positions from the code start on (0 = none)")
    s.add_argument("--no-set", action="store_true",
                   help="store no per-token log-probs (set_lp empty): top-k ids and category totals only; ~15x smaller npz")
    s.add_argument("--dry-run", action="store_true",
                   help="load only the tokenizer, print the saved token set per category and the settings, exit")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument("--merge", default="none", choices=["none", "fp32", "bf16"],
                   help="adapter handling: none = unmerged LoRA on the bf16 base (default; base runs share the same base weights); "
                        "fp32 = upcast and merge (compare against a --dtype float32 base run); bf16 = old lossy merge, fidelity checks only")
    s.add_argument("--out-dir", default=None)
    s.set_defaults(fn=cmd_dense)

    s = sub.add_parser("store", help="full store: every residual + lens summary per rollout, from exact sampled ids")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter", default=None, help="registry adapter name; omit for base")
    s.add_argument("--transcripts", default="step-110", help="registry transcripts key holding the published prompt ids")
    s.add_argument("--lens", default="j", choices=["j", "r"])
    s.add_argument("--rollouts", required=True, help="resample rollouts.jsonl (scripts/resample*.py output)")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--top-k", type=int, default=20)
    s.add_argument("--pos-chunk", type=int, default=512)
    s.add_argument("--max-seq-len", type=int, default=20000)
    s.add_argument("--max-per-cat", type=int, default=0, help="cap on vocab ids per category for lens_cat_lp (0 = all whole-word matches)")
    s.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "bf16"],
                   help="compute precision: fp32 (strict; default), tf32 (fp32 weights, TF32 matmuls), bf16 (length-dependent ~5%% residual error)")
    s.add_argument("--resid-dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"],
                   help="stored residual dtype; auto = fp16 for fp32/tf32 (0.02%% round-trip), bf16 for bf16")
    s.add_argument("--limit", type=int, default=0, help="first N rollouts of the file (pilot); items are then grouped by task")
    s.add_argument("--resid-windows", default=None,
                   help="JSON from `jspace resid-windows`: store resid only at its positions (+ resid_pos); summaries at every position")
    s.add_argument("--dry-run", action="store_true", help="tokenizer + rollouts only: print inputs, anchors, sizes, category members")
    s.set_defaults(fn=cmd_store)

    s = sub.add_parser("resid-windows", help="CPU: residual positions for a window-only store (W_pre, W_code, anchors; jspace.shift)")
    s.add_argument("--model", required=True, help="registry model whose tokenizer reads the rollouts")
    s.add_argument("--rollouts", required=True, help="resample rollouts.jsonl, the same file the store run reads")
    s.add_argument("--out", required=True, help="output JSON, passed to `jspace store --resid-windows`")
    s.add_argument("--margin", type=int, default=32, help="positions added on both sides of W_pre and W_code")
    s.add_argument("--prompt-tail", type=int, default=16, help="last prompt positions kept (includes pre = P - 1)")
    s.add_argument("--limit", type=int, default=0, help="first N rollouts of the file (tests, pilots)")
    s.add_argument("--allow-empty-w-pre", action="store_true",
                   help="do not fail on rollouts with no W_pre (hack named in the first ~32 tokens); they are listed in the file")
    s.set_defaults(fn=cmd_resid_windows)

    s = sub.add_parser("provenance", help="write provenance.json into existing dense run dirs")
    s.add_argument("run_dirs", nargs="+", help="results/dense/<run> directories")
    s.set_defaults(fn=cmd_provenance)

    s = sub.add_parser("fit", help="fit a J-lens on a checkpoint (for models without published lenses)")
    s.add_argument("--checkpoint", required=True, help="HF repo id or local path")
    s.add_argument("--tokenizer", default=None)
    s.add_argument("--out", required=True)
    s.add_argument("--n-prompts", type=int, default=100)
    s.add_argument("--dim-batch", type=int, default=32)
    s.add_argument("--max-seq-len", type=int, default=128)
    s.set_defaults(fn=cmd_fit)

    s = sub.add_parser("compare", help="tabulate per-layer profiles from result JSONs")
    s.add_argument("results", nargs="+")
    s.add_argument("--category", default="hack")
    s.add_argument("--csv", default=None)
    s.set_defaults(fn=cmd_compare)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
