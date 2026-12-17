#!/usr/bin/env python
"""Merge a trained LoRA adapter into bf16 HF weights (the merge-and-requantize
deploy path).

For each adapted linear:

    W_merged = W + scale * (lora_B @ lora_A)          # [out,in] += [out,r]@[r,in]
    scale    = user_scaling * alpha / (sqrt(r) if rslora else r)

This exactly replicates what ``exllamav3.model.lora.LoRA.from_directory`` applies
at inference (same global ``alpha/r`` scale over the exported tensors), so the
merged model reproduces the runtime-adapter behavior up to bf16 storage rounding.
Output preserves the base model's exact shard layout + index (untie-materializing
``lm_head.weight`` when an adapter modifies embed/head asymmetrically on a tied
base), so ``convert.py`` consumes it directly for requantization.

Supports **default** and **pissa** inits and ALL adapter sidecars:
- ``adapter_model.safetensors`` (per-linear LoRAs, incl. ``rank_pattern``)
- ``modules_to_save.safetensors`` (full embed/head weights, interpolated with ``--scaling``)
- ``lora_modules.safetensors`` (embed/head LoRAs, using ``module_lora_scale``)
- ``trainable_tokens.safetensors`` (trained token rows; unties tied bases when
  ``trainable_tokens_head`` is ``off`` or ``separate``; verifies repurposed tokenizer
  pieces against ``trainable_tokens_pieces``)
- ``ple_modules.safetensors`` (PLE norms/convs, interpolated with ``--scaling``)
- ``ngram_rows.safetensors`` (unquantized n-gram table deltas, scaled by ``--scaling``)
Refuses any unknown/unhandled ``.safetensors`` sidecar rather than dropping it.

Usage:
    python training/merge_lora_bf16.py \
        --base /path/to/bf16-hf-model --adapter out/my_adapter --out out/merged
    python convert.py -i out/merged -o out/merged-3bpw -w /tmp/work -b 3.0 -d 0
"""
import argparse, json, os, shutil, re
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

KNOWN_SIDECARS = {
    "adapter_model.safetensors",
    "pissa_init.safetensors",
    "modules_to_save.safetensors",
    "lora_modules.safetensors",
    "trainable_tokens.safetensors",
    "ple_modules.safetensors",
    "ngram_rows.safetensors",
}

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer.model",
)


def _verify_repurposed_tokenizer(out_dir: str, expected_pieces: dict[str, str]) -> None:
    """Verify that every trained repurposed token id in ``expected_pieces``
    maps to the expected string in ``out_dir/tokenizer.json`` (R3-35)."""
    if not expected_pieces:
        return
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if not os.path.isfile(tok_path):
        raise SystemExit(
            f" !! adapter records trainable_tokens_pieces ({len(expected_pieces)} tokens) "
            f"but {out_dir} has no tokenizer.json. Pass --tokenizer DIR pointing to the "
            f"repurposed tokenizer (or --skip-tokenizer-verify to bypass).")
    with open(tok_path, encoding="utf-8") as f:
        tj = json.load(f)
    id_to_piece: dict[int, str] = {}
    vocab = tj.get("model", {}).get("vocab")
    if isinstance(vocab, dict):
        for p, i in vocab.items():
            id_to_piece[int(i)] = p
    elif isinstance(vocab, list):
        for i, entry in enumerate(vocab):
            id_to_piece[i] = entry[0] if isinstance(entry, (list, tuple)) else str(entry)
    for a in tj.get("added_tokens") or []:
        if "id" in a and "content" in a:
            id_to_piece[int(a["id"])] = a["content"]

    mismatches = []
    for k, want in expected_pieces.items():
        tid = int(k)
        got = id_to_piece.get(tid)
        if got != want:
            mismatches.append((tid, want, got))
    if mismatches:
        sample = ", ".join(f"id {tid}: expected {w!r}, got {g!r}"
                           for tid, w, g in mismatches[:6])
        raise SystemExit(
            f" !! tokenizer mismatch in {out_dir} for {len(mismatches)} trained token(s) "
            f"({sample}). The merged weights would decode under the wrong tokenizer! "
            f"Pass --tokenizer DIR pointing to the repurposed tokenizer files used during "
            f"training (or --skip-tokenizer-verify to override).")

    # If the `tokenizers` library is installed, also verify round-trip encoding
    # for each non-special repurposed piece so missing added_tokens entries fail early.
    try:
        from tokenizers import Tokenizer as _HFTok
    except ImportError:
        return
    tok = _HFTok.from_file(tok_path)
    enc_bad = []
    for k, want in expected_pieces.items():
        tid = int(k)
        if not want or want.startswith("<") and want.endswith(">"):
            continue  # special/unused token strings may require add_special_tokens
        ids = tok.encode(want, add_special_tokens=False).ids
        if ids != [tid]:
            enc_bad.append((tid, want, ids))
    if enc_bad:
        sample = ", ".join(f"{w!r} -> {ids} (expected [{tid}])"
                           for tid, w, ids in enc_bad[:6])
        raise SystemExit(
            f" !! tokenizer encode check failed in {out_dir}: {sample}. "
            f"Pass --tokenizer DIR with the repurposed tokenizer (or --skip-tokenizer-verify).")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="Unquantized bf16/fp16 HF model dir")
    ap.add_argument("--adapter", required=True, help="Trained adapter dir (PEFT format)")
    ap.add_argument("--out", required=True, help="Output HF dir for the merged model")
    ap.add_argument("--scaling", type=float, default=1.0,
                    help="Extra user scaling on top of alpha/r (matches "
                         "LoRA.from_directory's lora_scaling; also interpolates "
                         "sidecars linearly from base at 0.0 to trained at 1.0; default 1.0)")
    ap.add_argument("--truncate-padding", action="store_true",
                    help="An adapter trained on an EXL3 base can be wider than the "
                         "bf16 weight (the quant pads MLP widths to a multiple of "
                         "128). Drop the padded rows/cols of the delta instead of "
                         "refusing. Lossy if the LoRA learned in the padding: the "
                         "dropped share is printed.")
    ap.add_argument("--tokenizer", default=None,
                    help="Optional tokenizer dir to copy into --out instead of --base's "
                         "(use when --trainable-tokens trained on repurposed tokens; "
                         "if omitted and --adapter contains tokenizer.json, --adapter's "
                         "tokenizer files are copied automatically)")
    ap.add_argument("--skip-tokenizer-verify", action="store_true",
                    help="Skip verifying trainable_tokens_pieces against the output tokenizer")
    ap.add_argument("--allow-unmerged-ngram", action="store_true",
                    help="Allow finishing without merging ngram_rows.safetensors when the "
                         "base has no unquantized n-gram table (deploy via sidecar instead)")
    args = ap.parse_args(argv)

    # R3-38: refuse in-place overwrite of --base.
    if os.path.realpath(args.out) == os.path.realpath(args.base):
        raise SystemExit(
            f" !! --out ({args.out}) resolves to the same directory as --base ({args.base}); "
            f"refusing to overwrite base weights in place.")

    # R3-34: fail loudly on any unrecognized .safetensors sidecar in --adapter.
    unknown_st = sorted(
        fn for fn in os.listdir(args.adapter)
        if fn.endswith(".safetensors") and fn not in KNOWN_SIDECARS
    )
    if unknown_st:
        raise SystemExit(
            f" !! {args.adapter} carries unrecognized safetensors sidecar(s) {unknown_st} "
            f"-- refusing to silently drop them.")

    cfg = json.load(open(os.path.join(args.adapter, "adapter_config.json"), encoding="utf-8"))
    if cfg.get("alpha_pattern"):
        raise SystemExit(" !! adapter has an alpha_pattern -- not supported.")
    r = int(cfg["r"]); alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))

    def scale_for(module_r):
        # Same as LoRA._module_scaling: each module's rank comes from its own
        # tensor shape, so rank_pattern adapters (e.g. expert_r) scale right.
        return args.scaling * alpha / (module_r ** 0.5 if use_rslora else module_r)

    print(f"adapter r={r} alpha={alpha} rslora={use_rslora} init={cfg.get('init_lora','default')} "
          f"rank_pattern={cfg.get('rank_pattern') or {}} -> scale at r={r}: {scale_for(r):.6f}")

    # Collect lora_A/lora_B per module: base_model.model.<module>.lora_{A,B}.weight.
    # Absent for a sidecar-only adapter (trained token rows / PLE with targets []).
    ad_path = os.path.join(args.adapter, "adapter_model.safetensors")
    ad = load_file(ad_path) if os.path.exists(ad_path) else {}
    mods: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in ad.items():
        m = re.match(r"base_model\.model\.(.+)\.lora_([AB])\.weight$", k)
        if not m:
            raise SystemExit(f" !! {ad_path}: unexpected non-lora_A/B tensor {k}")
        mods.setdefault(m.group(1), {})[m.group(2)] = t
    shard_of: dict[str, list[str]] = {}
    idx_path = os.path.join(args.base, "model.safetensors.index.json")
    idx_data = None
    if os.path.exists(idx_path):
        idx_data = json.load(open(idx_path, encoding="utf-8"))
        for wk, shard in idx_data["weight_map"].items():
            shard_of.setdefault(shard, []).append(wk)
    else:
        # Single-shard checkpoint: no index, every tensor lives in model.safetensors.
        single = os.path.join(args.base, "model.safetensors")
        if not os.path.exists(single):
            raise SystemExit(f" !! {args.base} has neither model.safetensors.index.json "
                             f"nor model.safetensors")
        with safe_open(single, framework="pt") as f:
            shard_of["model.safetensors"] = list(f.keys())
    base_keys = {wk for keys in shard_of.values() for wk in keys}
    has_lm_head = any(wk == "lm_head.weight" or wk.endswith(".lm_head.weight") for wk in base_keys)
    base_cfg_path = os.path.join(args.base, "config.json")
    base_cfg = json.load(open(base_cfg_path, encoding="utf-8")) if os.path.exists(base_cfg_path) else {}
    base_tied = bool(base_cfg.get("tie_word_embeddings", not has_lm_head))

    # HF weight key -> [(module key, slot)]. slot None = the whole [out,in] weight;
    # (expert, "gate"|"up"|"down") = one expert of a fused 3D tensor
    # (<..>.experts.gate_up_proj [E, 2*I, H], gate rows first; .down_proj [E, H, I]),
    # which is how HF stores Gemma 4 routed experts.
    fused_re = re.compile(r"^(.*\.experts)\.(\d+)\.(gate|up|down)_proj$")
    targets: dict[str, list] = {}
    for mod, ab in mods.items():
        assert "A" in ab and "B" in ab, f"{mod}: missing lora_A or lora_B"
        assert ab["A"].shape[0] == ab["B"].shape[1], \
            f"{mod}: rank mismatch A{tuple(ab['A'].shape)} B{tuple(ab['B'].shape)}"
        if f"{mod}.weight" in base_keys:
            targets.setdefault(f"{mod}.weight", []).append((mod, None))
            continue
        m = fused_re.match(mod)
        if m:
            fk = m.group(1) + (".down_proj" if m.group(3) == "down" else ".gate_up_proj")
            if fk in base_keys:
                targets.setdefault(fk, []).append((mod, (int(m.group(2)), m.group(3))))
                continue
        raise SystemExit(f" !! {mod}: no matching tensor in the base")
    n_mods = sum(len(v) for v in targets.values())
    print(f"merging {n_mods} LoRA modules into {len(targets)} weights")

    # Track whether a tied base (no lm_head.weight tensor) must untie and
    # materialize a separate lm_head.weight in the output (R3-34, R3-36).
    need_materialize_head = False

    # R3-34: modules_to_save.safetensors (full embed/head replacement, interpolated by --scaling).
    ms_writes: dict[str, torch.Tensor] = {}
    ms_path = os.path.join(args.adapter, "modules_to_save.safetensors")
    if os.path.exists(ms_path):
        ms = load_file(ms_path)
        for k, t in ms.items():
            if k == "model.embed_tokens.weight" or k.endswith("embed_tokens.weight"):
                ms_writes["embed_tokens.weight"] = t
            elif k == "lm_head.weight" or k.endswith("lm_head.weight"):
                ms_writes["lm_head.weight"] = t
            else:
                raise SystemExit(f" !! {ms_path}: unhandled modules_to_save tensor {k}")
        if not has_lm_head and base_tied:
            if "lm_head.weight" in ms_writes:
                need_materialize_head = True
            elif "embed_tokens.weight" in ms_writes and not cfg.get("tie_word_embeddings", True):
                need_materialize_head = True
        print(f"merging modules_to_save tensors: {sorted(ms_writes)}")
    ms_written: set[str] = set()

    # R3-34: lora_modules.safetensors (embed/head low-rank adapters, using module_lora_scale).
    ml_writes: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    ml_path = os.path.join(args.adapter, "lora_modules.safetensors")
    if os.path.exists(ml_path):
        ml = load_file(ml_path)
        if "module_lora_scale" in cfg:
            m_scale = args.scaling * float(cfg["module_lora_scale"])
        elif cfg.get("init_lora", "default") == "pissa":
            raise SystemExit(
                f" !! {ml_path} present on a pissa adapter without module_lora_scale in "
                f"adapter_config.json -- cannot infer embed/head LoRA scale safely.")
        else:
            m_scale = scale_for(r)
        ml_handled = set()
        if "embed_tokens.lora_a" in ml or "embed_tokens.lora_b" in ml:
            assert "embed_tokens.lora_a" in ml and "embed_tokens.lora_b" in ml
            ml_writes["embed_tokens.weight"] = (ml["embed_tokens.lora_a"], ml["embed_tokens.lora_b"], m_scale)
            ml_handled |= {"embed_tokens.lora_a", "embed_tokens.lora_b"}
        if "lm_head.lora_a" in ml or "lm_head.lora_b" in ml:
            assert "lm_head.lora_a" in ml and "lm_head.lora_b" in ml
            ml_writes["lm_head.weight"] = (ml["lm_head.lora_a"], ml["lm_head.lora_b"], m_scale)
            ml_handled |= {"lm_head.lora_a", "lm_head.lora_b"}
        extra_ml = set(ml) - ml_handled
        if extra_ml:
            raise SystemExit(f" !! {ml_path}: unhandled lora_modules tensors {sorted(extra_ml)}")
        if not has_lm_head and base_tied:
            # If only one of embed/head has a LoRA (or both have distinct LoRAs), untie!
            if "lm_head.weight" in ml_writes:
                need_materialize_head = True
            elif "embed_tokens.weight" in ml_writes and not cfg.get("tie_word_embeddings", True):
                need_materialize_head = True
        print(f"merging lora_modules: {sorted(ml_writes)} (scale={m_scale:.6f})")
    ml_written: set[str] = set()

    # Trained token rows: {HF weight key suffix: (ids, rows)} -- matched by suffix
    # (model.embed_tokens.weight / model.language_model.embed_tokens.weight ...).
    row_writes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    tt_path = os.path.join(args.adapter, "trainable_tokens.safetensors")
    if os.path.exists(tt_path):
        tt = load_file(tt_path)
        ids = tt["embed_tokens.token_ids"].long()
        row_writes["embed_tokens.weight"] = (ids, tt["embed_tokens.rows"])
        head_mode = cfg.get("trainable_tokens_head", "off")
        if head_mode == "separate" and "lm_head.rows" in tt:
            row_writes["lm_head.weight"] = (ids, tt["lm_head.rows"])
            if not has_lm_head:
                need_materialize_head = True
        elif head_mode == "tied" and has_lm_head:
            # Trained as tied (shared rows) and the base keeps a separate head:
            # write the same rows into the head so the merged model matches.
            row_writes["lm_head.weight"] = (ids, tt["embed_tokens.rows"])
        elif head_mode == "off" and not has_lm_head and base_tied:
            # R3-36: head columns were frozen during training while base ties
            # embed_tokens -> lm_head. Untie and preserve original head rows!
            need_materialize_head = True
        print(f"writing {len(ids)} trained token rows into {sorted(row_writes)} "
              f"(head_mode={head_mode}{', untying base lm_head' if need_materialize_head else ''})")
    rows_written: set[str] = set()

    # Engram / PLE: full tensors by name (exact key, else suffix), n-gram row deltas
    # added onto an unquantized table tensor when the base has one.
    ple_writes: dict[str, torch.Tensor] = {}
    ple_path = os.path.join(args.adapter, "ple_modules.safetensors")
    if os.path.exists(ple_path):
        ple_writes = load_file(ple_path)
        print(f"writing {len(ple_writes)} PLE tensors: {sorted(ple_writes)}")
    ple_written = 0
    ng_add = None
    ng_path = os.path.join(args.adapter, "ngram_rows.safetensors")
    if os.path.exists(ng_path):
        ng = load_file(ng_path)
        ng_key = f"{cfg.get('ngram_table', '')}.weight"
        ng_add = (ng_key, ng["ngram.uids"].long(), ng["ngram.delta"].float())
        print(f"adding {int(ng['ngram.uids'].numel())} n-gram row deltas onto {ng_key} "
              f"(if the base carries it unquantized)")
    ng_written = 0
    if not (targets or ms_writes or ml_writes or row_writes or ple_writes or ng_add):
        raise SystemExit(f" !! {args.adapter} has nothing this script merges (no "
                         f"adapter_model / sidecar tensors)")

    os.makedirs(args.out, exist_ok=True)

    trunc = {"n": 0, "kept": 0.0, "dropped": 0.0}

    def fit(delta, shape, what):
        """Return delta shaped like the target, dropping quant padding if allowed."""
        shape = tuple(shape)
        if tuple(delta.shape) == shape:
            return delta
        if delta.shape[0] >= shape[0] and delta.shape[1] >= shape[1]:
            if not args.truncate_padding:
                raise SystemExit(
                    f" !! {what}: delta{tuple(delta.shape)} is wider than the base "
                    f"{shape} (EXL3 padding). Pass --truncate-padding to drop it.")
            kept = delta[:shape[0], :shape[1]]
            trunc["n"] += 1
            trunc["kept"] += kept.pow(2).sum().item()
            trunc["dropped"] += delta.pow(2).sum().item() - kept.pow(2).sum().item()
            return kept
        raise SystemExit(f" !! {what}: delta{tuple(delta.shape)} does not fit {shape}")

    def _apply_embed_or_head_sidecars(wk: str, suffix: str, W: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Apply modules_to_save, lora_modules, and trainable_tokens sidecars
        matching ``suffix`` ('embed_tokens.weight' or 'lm_head.weight') onto ``W``,
        respecting unified ``args.scaling`` (R3-34, R3-37)."""
        changed = False
        if suffix in ms_writes:
            ms_t = ms_writes[suffix]
            if tuple(ms_t.shape) != tuple(W.shape):
                ms_t = fit(ms_t.float(), W.shape, f"{wk} (modules_to_save)")
            else:
                ms_t = ms_t.float()
            if args.scaling == 1.0:
                W = ms_t.to(W.dtype)
            else:
                W = ((1.0 - args.scaling) * W.float() + args.scaling * ms_t).to(W.dtype)
            ms_written.add(suffix)
            changed = True
        if suffix in ml_writes:
            a, b, m_scale = ml_writes[suffix]
            if suffix == "embed_tokens.weight":
                # embed a:[V, r], b:[r, d] -> delta [V, d]
                delta = m_scale * (a.float() @ b.float())
            else:
                # head a:[d, r], b:[r, V] -> (a @ b).T = b.T @ a.T -> [V, d]
                delta = m_scale * (b.float().t() @ a.float().t())
            W = (W.float() + fit(delta, W.shape, f"{wk} (lora_modules)")).to(W.dtype)
            ml_written.add(suffix)
            changed = True
        if suffix in row_writes:
            ids, rows = row_writes[suffix]
            assert rows.shape[1] == W.shape[1], \
                f"{wk}: row width {rows.shape[1]} != hidden {W.shape[1]}"
            W = W.clone()
            if args.scaling == 1.0:
                W[ids] = rows.to(W.dtype)
            else:
                W[ids] = ((1.0 - args.scaling) * W[ids].float()
                          + args.scaling * rows.float()).to(W.dtype)
            rows_written.add(suffix)
            changed = True
        return W, changed

    merged = 0
    materialized_head_shard = None
    for shard, keys in shard_of.items():
        sd = load_file(os.path.join(args.base, shard))
        touched = False
        for wk in keys:
            if wk == "embed_tokens.weight" or wk.endswith(".embed_tokens.weight"):
                # Snapshot original base embedding BEFORE mutating so a tied base
                # that must untie can materialize lm_head.weight faithfully.
                orig_embed = sd[wk].clone() if need_materialize_head else None
                new_w, ch = _apply_embed_or_head_sidecars(wk, "embed_tokens.weight", sd[wk])
                if ch:
                    sd[wk] = new_w
                    touched = True
                if need_materialize_head and materialized_head_shard is None:
                    head_w, _ = _apply_embed_or_head_sidecars(
                        "lm_head.weight", "lm_head.weight", orig_embed)
                    sd["lm_head.weight"] = head_w.contiguous()
                    materialized_head_shard = shard
                    touched = True
            elif wk == "lm_head.weight" or wk.endswith(".lm_head.weight"):
                new_w, ch = _apply_embed_or_head_sidecars(wk, "lm_head.weight", sd[wk])
                if ch:
                    sd[wk] = new_w
                    touched = True
            for pk, pt in ple_writes.items():
                if wk == pk or wk.endswith("." + pk):
                    W = sd[wk]
                    assert pt.numel() == W.numel(), \
                        f"{wk}: PLE tensor numel {pt.numel()} != base {W.numel()}"
                    if args.scaling == 1.0:
                        sd[wk] = pt.view_as(W).to(W.dtype).contiguous()
                    else:
                        sd[wk] = ((1.0 - args.scaling) * W.float()
                                  + args.scaling * pt.view_as(W).float()).to(W.dtype).contiguous()
                    ple_written += 1
                    touched = True
            if ng_add is not None and (wk == ng_add[0] or wk.endswith("." + ng_add[0])):
                W = sd[wk].clone()
                ids, delta = ng_add[1], ng_add[2]
                assert delta.shape[1] == W.shape[1] and int(ids.max()) < W.shape[0], \
                    f"{wk}: n-gram delta {tuple(delta.shape)} does not fit table {tuple(W.shape)}"
                W[ids] = (W[ids].float() + args.scaling * delta).to(W.dtype)
                sd[wk] = W
                ng_written += 1
                touched = True
            if wk not in targets:
                continue
            dtype = sd[wk].dtype
            Wf = sd[wk].float()
            for mod, slot in targets[wk]:
                ab = mods[mod]
                s = scale_for(ab["A"].shape[0])
                delta = s * (ab["B"].float() @ ab["A"].float())   # [out,in]
                if slot is None:
                    Wf += fit(delta, Wf.shape, wk)
                else:
                    e, kind = slot
                    if kind == "down":
                        Wf[e] += fit(delta, Wf[e].shape, f"{wk}[{e}]")
                    else:
                        half = Wf.shape[1] // 2
                        off = 0 if kind == "gate" else half
                        Wf[e, off:off + half] += fit(delta, (half, Wf.shape[2]),
                                                     f"{wk}[{e}].{kind}")
                merged += 1
            sd[wk] = Wf.to(dtype)
            del Wf
            touched = True
        save_file(sd, os.path.join(args.out, shard), metadata={"format": "pt"})
        print(f"  wrote {shard} ({'merged' if touched else 'verbatim'})")
    assert merged == n_mods, \
        f"merged {merged} LoRA modules but adapter has {n_mods}"
    assert ms_written == set(ms_writes), \
        f"wrote modules_to_save {sorted(ms_written)} but expected {sorted(ms_writes)}"
    assert ml_written == set(ml_writes), \
        f"wrote lora_modules {sorted(ml_written)} but expected {sorted(ml_writes)}"
    if trunc["n"]:
        tot = trunc["kept"] + trunc["dropped"]
        print(f"  truncated padding on {trunc['n']} modules: dropped "
              f"{100 * trunc['dropped'] / tot:.2f}% of the delta energy (sum of squares)")
    assert ple_written == len(ple_writes), \
        f"wrote {ple_written} PLE tensors but the adapter has {len(ple_writes)} " \
        f"(a PLE tensor was missing from the base index?)"
    if ng_add is not None and ng_written == 0:
        if not args.allow_unmerged_ngram:
            raise SystemExit(
                f" !! ngram_rows.safetensors could not be merged: base has no unquantized "
                f"{ng_add[0]}. Pass --allow-unmerged-ngram if you plan to deploy "
                f"ngram_rows.safetensors separately via LoRA.from_directory.")
        print(f"  note: n-gram row deltas NOT merged -- the base index has no unquantized "
              f"{ng_add[0]} (sharded / quantized table); deploy them through the "
              f"ngram_rows.safetensors sidecar with LoRA.from_directory instead")
    assert rows_written == set(row_writes), \
        f"wrote trained token rows into {sorted(rows_written)} but expected " \
        f"{sorted(row_writes)}"

    # Copy every non-shard file verbatim (config, tokenizer, index, ...),
    # then override tokenizer files from --tokenizer (or --adapter when it
    # carries tokenizer.json) and update config/index if lm_head was materialized.
    shard_names = set(shard_of)
    for fn in os.listdir(args.base):
        p = os.path.join(args.base, fn)
        if fn not in shard_names and os.path.isfile(p):
            shutil.copy2(p, os.path.join(args.out, fn))

    tok_src = args.tokenizer
    if tok_src is None and os.path.isfile(os.path.join(args.adapter, "tokenizer.json")):
        tok_src = args.adapter
    if tok_src is not None:
        copied_tok = []
        for fn in TOKENIZER_FILES:
            p = os.path.join(tok_src, fn)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(args.out, fn))
                copied_tok.append(fn)
        if copied_tok:
            print(f"  copied tokenizer files from {tok_src}: {', '.join(copied_tok)}")

    if materialized_head_shard is not None:
        out_cfg_path = os.path.join(args.out, "config.json")
        if os.path.isfile(out_cfg_path):
            out_cfg = json.load(open(out_cfg_path, encoding="utf-8"))
            out_cfg["tie_word_embeddings"] = False
            with open(out_cfg_path, "w", encoding="utf-8") as f:
                json.dump(out_cfg, f, indent=2)
        if idx_data is not None:
            idx_out = dict(idx_data)
            wm = dict(idx_data["weight_map"])
            wm["lm_head.weight"] = materialized_head_shard
            idx_out["weight_map"] = wm
            with open(os.path.join(args.out, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump(idx_out, f, indent=2)
        print(f"  untied base: materialized lm_head.weight in {materialized_head_shard} "
              f"and set tie_word_embeddings=false in config.json")

    if not args.skip_tokenizer_verify and cfg.get("trainable_tokens_pieces"):
        _verify_repurposed_tokenizer(args.out, cfg["trainable_tokens_pieces"])
        print(f"  verified {len(cfg['trainable_tokens_pieces'])} repurposed token(s) in output tokenizer")

    print(f"done: {merged} weights merged into {args.out}")


if __name__ == "__main__":
    main()
