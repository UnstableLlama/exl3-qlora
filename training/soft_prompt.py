#!/usr/bin/env python
"""
Soft prompts: train a few input vectors against a frozen EXL3 model.

The training itself is the trainer's ``--trainable-tokens`` with ``--targets``
empty (only those embedding rows train). This tool does the parts around it:

  prepare   Pick spare ``<unusedN>`` tokens, put them in the chat template, and
            write the init (each row starts as one token of a real prompt) and
            a ready-to-run training config.
  export    Turn the trained adapter into one small portable .safetensors file.
  bake      Copy a model directory with the vectors written into its embedding
            table and the tokens in its chat template, so any engine runs it
            with no soft-prompt support. Works on EXL3 quants (their embedding
            table is unquantized) and on plain HF weights (e.g. to make a GGUF).

    python training/soft_prompt.py prepare --model M --out sp/cat \\
        --init-text "You are a cat. You only ever meow." --dataset cat.jsonl
    python training/qlora_train.py --config sp/cat/train.yaml
    python training/soft_prompt.py export --prep sp/cat --adapter sp/cat/adapter \\
        --out cat.safetensors
    python training/soft_prompt.py bake --soft-prompt cat.safetensors \\
        --model M --out M-cat

File format: tensor ``soft_prompt`` [rows, hidden], holding the vectors the
decoder receives (the model's embedding scale, if any, already applied), and
string metadata (``format``, ``architecture``, ``base_model``, ``hidden_size``,
``embed_scale``, ``tokens``, ``placement``). :func:`load_soft_prompt` reads and
checks one; :func:`to_mm_embedding` wraps it for ``generator.generate(...,
embeddings=[...])``, which needs no spare tokens and no edited model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FORMAT = "exl3-soft-prompt-v1"
MARKER = "{#- exl3 soft prompt -#}"
SPARE_RE = re.compile(r"<[|｜]*(?:unused|reserved)[\w▁]*[|｜]*>", re.IGNORECASE)
PLACEMENTS = ("system", "user")
MAX_ROWS = 1024


# --- model directory helpers -------------------------------------------------

def _read_json(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def _write_json(path, obj):
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _load_tokenizer(model_dir):
    from tokenizers import Tokenizer
    path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(path):
        raise SystemExit(f"no tokenizer.json in {model_dir}")
    return Tokenizer.from_file(path)


def _architecture(model_dir):
    return (_read_json(os.path.join(model_dir, "config.json")).get("architectures") or [""])[0]


def read_header(path):
    """``(header, data_start)`` of a .safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def find_embedding(model_dir, key=None):
    """``(file name, tensor key, info, data_start)`` of the input embedding."""
    hits, quantized = [], False
    for fn in sorted(os.listdir(model_dir)):
        if not fn.endswith(".safetensors"):
            continue
        header, start = read_header(os.path.join(model_dir, fn))
        for k, info in header.items():
            if k == "__metadata__":
                continue
            if key is not None:
                match = k == key
            else:
                # (Spark's HF weights use model.embedding.weight)
                match = re.search(r"(^|\.)(embed_tokens|embedding)\.weight$", k) \
                    and not re.search(r"visual|vision|audio|mtp", k)
                quantized |= k.endswith("embed_tokens.trellis")
            if match:
                hits.append((fn, k, info, start))
    if not hits:
        raise SystemExit(f"no {'tensor ' + key if key else 'input embedding table'} in {model_dir}"
                         + (" (its table is quantized, so rows cannot be written into it)"
                            if quantized else ""))
    if len(hits) > 1:
        raise SystemExit("several embedding tables found, pick one with --embed-key: "
                         + ", ".join(h[1] for h in hits))
    fn, k, info, start = hits[0]
    if info["dtype"] not in ("BF16", "F16", "F32") or len(info["shape"]) != 2:
        raise SystemExit(f"{k}: cannot write rows into {info['dtype']} {info['shape']}")
    return hits[0]


# --- chat template -----------------------------------------------------------

def patch_template(source, text, placement="system"):
    """Put ``text`` (the soft-prompt tokens) in front of the system message
    (adding one if the conversation has none), or of every user message.

    Works by rewriting ``messages`` at the top of the template, so the
    template's own logic stays as it is. ``user`` repeats the tokens each turn,
    which keeps them near the reply on models with sliding-window attention."""
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}")
    if MARKER in source:
        raise ValueError("this chat template already carries a soft prompt")
    lit = json.dumps(text)      # ASCII-escaped, a valid Jinja string literal

    def joined(content, sep):
        return (f"(({lit} + {sep} + {content}) if {content} is string else "
                f"([{{'type': 'text', 'text': {lit}}}] + ({content} or [])))")

    if placement == "system":
        body = (
            "{%- if messages and messages[0]['role'] == 'system' -%}"
            "{%- set messages = [{'role': 'system', 'content': "
            + joined("messages[0]['content']", r'"\n"') +
            "}] + messages[1:] -%}"
            "{%- elif messages -%}"
            "{%- set messages = [{'role': 'system', 'content': " + lit + "}] + messages -%}"
            "{%- endif -%}")
    else:
        body = (
            "{%- set sp = namespace(messages=[]) -%}"
            "{%- for m in messages -%}"
            "{%- if m['role'] == 'user' -%}"
            "{%- set sp.messages = sp.messages + [{'role': 'user', 'content': "
            + joined("m['content']", '""') + "}] -%}"
            "{%- else -%}{%- set sp.messages = sp.messages + [m] -%}{%- endif -%}"
            "{%- endfor -%}"
            "{%- set messages = sp.messages -%}")
    return MARKER + body + "\n" + source


def _probe(source, text, special_tokens):
    """Render the patched template the way the trainer will. Returns the
    template variables training needs (``{}`` or thinking off)."""
    from chat_jinja import compile_chat_template, make_jinja_segment_builder
    build = make_jinja_segment_builder(compile_chat_template(source), special_tokens)
    reply = "EXL3PROBE"
    turns = [{"role": "user", "content": "a"}, {"role": "assistant", "content": reply},
             {"role": "user", "content": "b"}, {"role": "assistant", "content": reply}]
    errors = []
    for tvars in ({}, {"enable_thinking": False}):
        ok = True
        for conv in (turns, [{"role": "system", "content": "s"}] + turns):
            try:
                segs = build(conv, template_vars=tvars)
            except ValueError as e:
                errors.append(str(e))
                ok = False
                break
            if text not in "".join(t for t, sup in segs if not sup):
                raise SystemExit("the soft-prompt tokens do not survive this chat template")
            # The supervised part must be the reply itself. On a template that
            # opens a <think> block, a reply with no reasoning is cut mid-tag.
            ok = ok and all(t.startswith(reply) for t, sup in segs if sup)
        if ok:
            return tvars
    raise SystemExit("this chat template cannot be used for soft-prompt training"
                     + (f": {errors[-1]}" if errors else
                        ": replies do not start where the generation prompt ends"))


# --- the portable file -------------------------------------------------------

def load_soft_prompt(path, architecture=None, hidden_size=None):
    """Read and check a soft-prompt file: ``(vectors [rows, hidden], metadata)``.
    Raises ValueError on anything malformed or made for a different model."""
    import torch
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        meta = dict(f.metadata() or {})
        if meta.get("format") != FORMAT or list(f.keys()) != ["soft_prompt"]:
            raise ValueError(f"{path} is not an {FORMAT} file")
        shape = f.get_slice("soft_prompt").get_shape()
        if len(shape) != 2 or not 1 <= shape[0] <= MAX_ROWS:
            raise ValueError(f"bad soft-prompt shape {shape}")
        if hidden_size is not None and shape[1] != hidden_size:
            raise ValueError(f"soft prompt is {shape[1]} wide, the model is {hidden_size}")
        if architecture is not None and meta.get("architecture") != architecture:
            raise ValueError(f"soft prompt was made for {meta.get('architecture')}, "
                             f"the model is {architecture}")
        vectors = f.get_tensor("soft_prompt")
    if not vectors.is_floating_point() or not bool(torch.isfinite(vectors).all()):
        raise ValueError("soft prompt holds non-finite or non-float values")
    return vectors, meta


def to_mm_embedding(vectors):
    """Wrap vectors for the generator. Put the result's ``text_alias`` in the
    prompt and pass it in ``embeddings=[...]``. Reuse one object per soft
    prompt: every new one gets new token ids, which defeats prefix caching."""
    import torch
    from exllamav3.tokenizer import MMEmbedding
    return MMEmbedding(embeddings=vectors,
                       token_string=torch.full((1, vectors.shape[0]), -1, dtype=torch.long))


# --- commands ----------------------------------------------------------------

def _pick_tokens(tok, model_dir, rows, wanted, template):
    vocab = tok.get_vocab(with_added_tokens=True)
    if wanted:
        ids = []
        for w in wanted:
            m = re.fullmatch(r"(\d+)(?:-(\d+))?", w)
            if m:
                ids += range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1)
            elif w in vocab:
                ids.append(vocab[w])
            else:
                raise SystemExit(f"--tokens: {w!r} is not a token")
        if len(set(ids)) != len(ids):
            raise SystemExit("--tokens: the same token is named twice")
        if len(ids) != rows:
            raise SystemExit(f"--tokens names {len(ids)} tokens for {rows} rows")
    else:
        added = {a["content"] for a in
                 _read_json(os.path.join(model_dir, "tokenizer.json")).get("added_tokens", [])}
        ids = sorted(i for p, i in vocab.items()
                     if p in added and SPARE_RE.fullmatch(p) and p not in template)
        if len(ids) < rows:
            raise SystemExit(f"only {len(ids)} spare tokens for {rows} rows; use fewer --rows "
                             f"or name some with --tokens")
        ids = ids[:rows]
    ids = sorted(ids)       # the trainer keeps its rows in id order
    pieces = [tok.id_to_token(i) for i in ids]
    if None in pieces:
        raise SystemExit(f"token id {ids[pieces.index(None)]} is not in the vocabulary")
    for before, after in (("", ""), ("\n", "\n"), ("a", "b")):
        got = tok.encode(before + "".join(pieces) + after, add_special_tokens=False).ids
        if not any(got[i:i + rows] == ids for i in range(len(got))):
            raise SystemExit("the chosen tokens do not encode to one id each in text; "
                             "pick registered special tokens with --tokens")
    return ids, pieces


def cmd_prepare(args):
    from chat_jinja import load_chat_template
    tok = _load_tokenizer(args.model)
    template = load_chat_template(args.model, args.chat_template_file)
    init = tok.encode(args.init_text, add_special_tokens=False).ids
    if not init:
        raise SystemExit("--init-text is empty")
    rows = args.rows or len(init)
    if not 1 <= rows <= MAX_ROWS:
        raise SystemExit(f"--rows must be 1..{MAX_ROWS}")
    if len(init) > rows:
        print(f" -- note: --init-text is {len(init)} tokens; only the first {rows} are used")
    ids, pieces = _pick_tokens(tok, args.model, rows, args.tokens, template)
    text = "".join(pieces)
    try:
        patched = patch_template(template, text, args.placement)
    except ValueError as e:
        raise SystemExit(str(e))

    cfg_path = os.path.join(args.model, "tokenizer_config.json")
    tcfg = _read_json(cfg_path) if os.path.exists(cfg_path) else {}
    special = {}
    for k in ("bos_token", "eos_token", "pad_token", "unk_token"):
        v = tcfg.get(k)
        special[k] = (v.get("content") if isinstance(v, dict) else v) or ""
    tvars = _probe(patched, text, special)

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    paths = {n: os.path.join(out, n) for n in
             ("chat_template.jinja", "init.json", "soft_prompt.json", "train.yaml")}
    exists = [p for p in paths.values() if os.path.exists(p)]
    if exists and not args.overwrite:
        raise SystemExit(f"{exists[0]} exists; pass --overwrite to replace it")
    with open(paths["chat_template.jinja"], "w", encoding="utf8") as f:
        f.write(patched)
    # One prompt token per row; a short prompt repeats to fill the rows.
    _write_json(paths["init.json"], {str(t): [init[i % len(init)]] for i, t in enumerate(ids)})
    _write_json(paths["soft_prompt.json"], {
        "format": FORMAT, "token_ids": ids, "tokens": pieces, "placement": args.placement,
        "architecture": _architecture(args.model), "init_text": args.init_text,
        "base_model": args.base_name or os.path.basename(os.path.abspath(args.model))})

    q = json.dumps      # JSON strings are valid YAML
    dataset = args.dataset or "REPLACE_ME.jsonl"
    if os.path.exists(dataset):
        dataset = os.path.abspath(dataset)
    lines = [
        "# Soft-prompt training: only the rows below train, every weight stays frozen.",
        f"model: {q(os.path.abspath(args.model))}",
        f"out: {q(os.path.join(out, 'adapter'))}",
        "targets: []                  # no LoRA",
        f"trainable_tokens: [{', '.join(q(str(i)) for i in ids)}]",
        f"trainable_tokens_init: {q(paths['init.json'])}",
        'trainable_tokens_head: "off"',
        f"lr: {args.lr}",
        "weight_decay: 0.0",
        f"steps: {args.steps}",
        "batch: 4",
        "grad_accum: 1",
        f"seq_len: {args.seq_len}",
        f"dataset: {q(dataset)}",
        f"messages_key: {q(args.messages_key)}",
        "prompt_format: jinja",
        f"chat_template_file: {q(paths['chat_template.jinja'])}",
        "min_response_words: 0        # keep one-word replies",
    ]
    if tvars:
        lines += [
            "# This template opens a <think> block by default. Rows without reasoning must be",
            "# rendered with thinking off. To train thinking too, add rows that have",
            '# reasoning_content and "template_vars": {"enable_thinking": true}.',
            f"template_vars: {q(json.dumps(tvars))}"]
    with open(paths["train.yaml"], "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print(f" -- {rows} rows: {pieces[0]} .. {pieces[-1]} (ids {ids[0]}..{ids[-1]}), "
          f"placed in the {args.placement} message")
    if tvars:
        print(" -- thinking is off for training rows (see the note in train.yaml)")
    print(f" -- wrote {out}/" + "{" + ",".join(paths) + "}")
    if not args.dataset:
        print(" -- set `dataset` in train.yaml before training")


def cmd_export(args):
    import torch
    from safetensors.torch import load_file, save_file
    man = _read_json(os.path.join(args.prep, "soft_prompt.json"))
    acfg = _read_json(os.path.join(args.adapter, "adapter_config.json"))
    path = os.path.join(args.adapter, "trainable_tokens.safetensors")
    if not os.path.exists(path):
        raise SystemExit(f"{args.adapter} has no trained token rows")
    others = [f for f in ("adapter_model.safetensors", "lora_modules.safetensors",
                          "modules_to_save.safetensors")
              if os.path.exists(os.path.join(args.adapter, f))]
    if others:
        raise SystemExit(f"the adapter also trained {', '.join(others)}; a soft prompt "
                         f"cannot carry that (train with targets: [])")
    tt = load_file(path)
    if tt["embed_tokens.token_ids"].tolist() != man["token_ids"]:
        raise SystemExit("the adapter's tokens do not match --prep")
    scale = acfg.get("trainable_tokens_embed_scale")
    if scale is None:
        raise SystemExit("adapter_config.json has no trainable_tokens_embed_scale "
                         "(saved by an older trainer); save the adapter again")
    vec = tt["embed_tokens.rows"].to(torch.float32) * scale
    vec = vec.to({"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]).contiguous()
    if not bool(torch.isfinite(vec).all()):
        raise SystemExit("the trained rows hold non-finite values")
    save_file({"soft_prompt": vec}, args.out, metadata={
        "format": FORMAT, "architecture": man["architecture"], "base_model": man["base_model"],
        "hidden_size": str(vec.shape[1]), "embed_scale": repr(float(scale)),
        "tokens": json.dumps(man["tokens"]), "placement": man["placement"]})
    size = os.path.getsize(args.out)
    print(f" -- wrote {args.out}: {vec.shape[0]} x {vec.shape[1]} {args.dtype}, {size:,} bytes "
          f"({4 * math.ceil(size / 3):,} characters as base64)")


def _patch_model_templates(out, text, placement):
    """Patch every place the model directory stores a chat template."""
    n = 0
    p = os.path.join(out, "chat_template.jinja")
    if os.path.exists(p):
        with open(p, encoding="utf8") as f:
            src = f.read()
        with open(p, "w", encoding="utf8") as f:
            f.write(patch_template(src, text, placement))
        n += 1
    for fn in ("chat_template.json", "tokenizer_config.json"):
        p = os.path.join(out, fn)
        if not os.path.exists(p):
            continue
        d = _read_json(p)
        tpl = d.get("chat_template")
        if isinstance(tpl, str):
            d["chat_template"] = patch_template(tpl, text, placement)
        elif isinstance(tpl, list):
            for t in tpl:
                t["template"] = patch_template(t["template"], text, placement)
        else:
            continue
        _write_json(p, d)
        n += 1
    return n


def cmd_bake(args):
    import torch
    arch = _architecture(args.model)
    fn, key, info, start = find_embedding(args.model, args.embed_key)
    vocab, hidden = info["shape"]
    try:
        vec, meta = load_soft_prompt(args.soft_prompt, arch, hidden)
    except ValueError as e:
        raise SystemExit(str(e))
    tok = _load_tokenizer(args.model)
    pieces = json.loads(meta["tokens"])
    ids = [tok.token_to_id(p) for p in pieces]
    if len(ids) != vec.shape[0] or None in ids or max(ids) >= vocab:
        raise SystemExit("this model's tokenizer does not have the soft prompt's tokens")
    base = os.path.basename(os.path.abspath(args.model))
    if meta["base_model"] != base:
        print(f" -- note: trained on {meta['base_model']}, baking into {base}")

    dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[info["dtype"]]
    rows = (vec.to(torch.float32) / float(meta["embed_scale"])).to(dtype)
    if not bool(torch.isfinite(rows).all()):
        raise SystemExit(f"the vectors do not fit in {info['dtype']}")
    raw = rows.contiguous().view(torch.uint8).numpy()

    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; bake writes a new directory")
    tmp = args.out.rstrip("/\\") + ".partial"
    if os.path.exists(tmp):
        raise SystemExit(f"{tmp} is left over from an interrupted bake; remove it first")
    # A real copy (links followed): the original model is never written to.
    shutil.copytree(args.model, tmp, ignore=shutil.ignore_patterns(".git", ".cache"))
    row_bytes = raw.shape[1]
    with open(os.path.join(tmp, fn), "r+b") as f:
        for i, r in zip(ids, raw):
            f.seek(start + info["data_offsets"][0] + i * row_bytes)
            f.write(r.tobytes())
    try:
        n = _patch_model_templates(tmp, "".join(pieces), meta["placement"])
    except ValueError as e:
        raise SystemExit(f"{e} ({tmp} left in place)")
    if not n:
        raise SystemExit(f"{args.model} has no chat template to put the tokens in "
                         f"({tmp} left in place)")
    os.rename(tmp, args.out)
    print(f" -- wrote {len(ids)} rows into {key} ({info['dtype']}) and patched {n} chat "
          f"template{'s' if n > 1 else ''}: {args.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="Template, init and training config")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init-text", required=True,
                   help="A prompt that already asks for the behaviour; row i starts as its token i")
    p.add_argument("--rows", type=int, default=None, help="Default: the length of --init-text")
    p.add_argument("--tokens", nargs="*", default=None,
                   help="Tokens, ids or a-b id ranges to use (default: the first spare ones)")
    p.add_argument("--placement", choices=PLACEMENTS, default="system",
                   help="In the system message, or in front of every user message")
    p.add_argument("--dataset", default=None)
    p.add_argument("--messages-key", default="messages")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--chat-template-file", default=None)
    p.add_argument("--base-name", default=None, help="Model name to record (default: dir name)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("export", help="Trained adapter -> portable .safetensors")
    p.add_argument("--prep", required=True, help="The directory `prepare` wrote")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("bake", help="Write a soft prompt into a copy of a model")
    p.add_argument("--soft-prompt", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--embed-key", default=None)
    p.set_defaults(fn=cmd_bake)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
