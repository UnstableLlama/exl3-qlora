"""
CPU tests for ``training/soft_prompt.py``: prepare -> (stand-in training) ->
export -> bake on a synthetic model directory, the template patch, and the
file checks. No compiled extension needed.

Run:  python tests/test_soft_prompt.py
"""
from __future__ import annotations
import importlib.util
import json
import os
import sys

import pytest

pytestmark = pytest.mark.nogpu
pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")
torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "training"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "training", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sp = _load("soft_prompt")
cj = _load("chat_jinja")
launcher = _load("qlora_train")

# Opens <think> by default and starts every turn with BOS, as Spark does.
TEMPLATE = (
    "{%- set enable_thinking = enable_thinking | default(true) %}"
    "{%- for m in messages %}"
    "{{- '<bos><' + m.role + '>' }}"
    "{%- if m.role == 'assistant' %}{{- '</think>' }}{%- endif %}"
    "{%- if m.content is string %}{{- m.content }}"
    "{%- else %}{%- for p in m.content %}{{- p.text }}{%- endfor %}{%- endif %}"
    "{{- '<eos>' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<bos><assistant>' }}"
    "{{- '<think>' if enable_thinking else '</think>' }}{%- endif %}")
HIDDEN = 8
SPARE = [f"<||unused{i}||>" for i in range(2, 12)]


def _model_dir(path, dtype=torch.bfloat16, extra=None):
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, trainers
    os.makedirs(path)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(
        ["you are a cat only ever meow"] * 5,
        trainers.BpeTrainer(vocab_size=80, special_tokens=["<bos>", "<eos>", "<unk>"]))
    tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPARE])
    tok.save(os.path.join(path, "tokenizer.json"))
    V = tok.get_vocab_size(with_added_tokens=True)
    torch.manual_seed(0)
    save_file({"a.first": torch.randn(3, 3),
               **(extra or {"model.embed_tokens.weight": torch.randn(V, HIDDEN).to(dtype)}),
               "lm_head.trellis": torch.arange(64, dtype=torch.int16)},
              os.path.join(path, "model.safetensors"))
    for fn, d in (("config.json", {"architectures": ["CatForCausalLM"]}),
                  ("tokenizer_config.json", {"bos_token": "<bos>", "chat_template": TEMPLATE})):
        with open(os.path.join(path, fn), "w") as f:
            json.dump(d, f)
    with open(os.path.join(path, "chat_template.jinja"), "w") as f:
        f.write(TEMPLATE)
    return tok


def _adapter(path, ids, rows, scale=1.0):
    os.makedirs(path)
    save_file({"embed_tokens.token_ids": torch.tensor(ids), "embed_tokens.rows": rows},
              os.path.join(path, "trainable_tokens.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump({"trainable_tokens_embed_scale": scale}, f)


def _prepare(m, out, *extra):
    sp.main(["prepare", "--model", str(m), "--out", str(out),
             "--init-text", "you are a cat", "--dataset", "cat.jsonl", *extra])
    with open(os.path.join(out, "soft_prompt.json"), encoding="utf8") as f:
        return json.load(f)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_prepare_export_bake(tmp_path, scale):
    m, prep, ad, out = (tmp_path / n for n in ("m", "prep", "ad", "baked"))
    tok = _model_dir(str(m))
    init_ids = tok.encode("you are a cat").ids
    man = _prepare(m, prep)
    ids = man["token_ids"]
    n = len(init_ids)
    assert man["tokens"] == SPARE[:n]

    # Row i starts as exactly token i of the init text.
    init = json.load(open(prep / "init.json"))
    assert [init[str(t)] for t in ids] == [[t] for t in init_ids]

    # The config goes through the launcher as a rows-only run; thinking is off
    # because this template would otherwise cut the reply inside </think>.
    argv = launcher.build_backend_argv(
        launcher.flatten_config(launcher.load_yaml(prep / "train.yaml")), str(prep / "train.yaml"))
    i = argv.index("--targets")
    assert i + 1 == len(argv) or argv[i + 1].startswith("--")
    i = argv.index("--trainable-tokens")
    assert argv[i + 1:i + 1 + n] == [str(t) for t in ids]
    assert argv[argv.index("--trainable-tokens-head") + 1] == "off"
    assert argv[argv.index("--min-response-words") + 1] == "0"
    assert json.loads(argv[argv.index("--template-vars") + 1]) == {"enable_thinking": False}

    rows = torch.randn(n, HIDDEN)
    _adapter(str(ad), ids, rows, scale)
    f = tmp_path / "cat.safetensors"
    sp.main(["export", "--prep", str(prep), "--adapter", str(ad), "--out", str(f)])
    vec, meta = sp.load_soft_prompt(str(f), "CatForCausalLM", HIDDEN)
    assert torch.equal(vec, (rows * scale).to(torch.bfloat16))      # decoder-input units
    for bad in (("DogForCausalLM", HIDDEN), ("CatForCausalLM", HIDDEN + 1)):
        with pytest.raises(ValueError):
            sp.load_soft_prompt(str(f), *bad)

    before = (m / "model.safetensors").read_bytes()
    sp.main(["bake", "--soft-prompt", str(f), "--model", str(m), "--out", str(out)])
    assert (m / "model.safetensors").read_bytes() == before         # the source is untouched
    old, new = load_file(m / "model.safetensors"), load_file(out / "model.safetensors")
    key = "model.embed_tokens.weight"
    expect = old[key].clone()
    expect[ids] = rows.to(torch.bfloat16)                           # table units again
    assert torch.equal(new.pop(key), expect)
    old.pop(key)
    assert all(torch.equal(new[k], old[k]) for k in old)

    # Both stored templates carry the tokens, and match what training rendered.
    trained = (prep / "chat_template.jinja").read_text()
    assert (out / "chat_template.jinja").read_text() == trained
    assert json.load(open(out / "tokenizer_config.json"))["chat_template"] == trained
    text = cj.compile_chat_template(trained)([{"role": "user", "content": "hi"}])
    got = tok.encode(text, add_special_tokens=False).ids
    assert any(got[i:i + n] == ids for i in range(len(got)))

    with pytest.raises(SystemExit):     # already baked
        sp.main(["bake", "--soft-prompt", str(f), "--model", str(out), "--out", str(tmp_path / "x")])


def test_init_by_token_id():
    """--trainable-tokens-init with id lists: each row is that exact base row.
    (The trainer imports the compiled extension, so its helpers are lifted out.)"""
    import ast
    import re
    path = os.path.join(_ROOT, "training", "qlora_train_native.py")
    with open(path, encoding="utf8") as f:
        tree = ast.parse(f.read())
    names = {"build_trainable_token_init", "_resolve_token_spec"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"re": re, "torch": torch}
    exec(compile(tree, path, "exec"), ns)
    table = torch.randn(10, 4)
    rows, _ = ns["build_trainable_token_init"](None, {"8": [3], "9": [1, 2]}, [8, 9], table)
    assert torch.equal(rows[8], table[3])
    assert torch.allclose(rows[9], table[[1, 2]].mean(0))
    with pytest.raises(SystemExit):
        ns["build_trainable_token_init"](None, {"8": [10]}, [8], table)


def test_placement():
    conv = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "user", "content": [{"type": "text", "text": "c"}]}]
    sys_ = [{"role": "system", "content": "s"}]
    plain = cj.compile_chat_template(TEMPLATE)

    r = cj.compile_chat_template(sp.patch_template(TEMPLATE, "XY", "system"))
    assert r(conv) == plain([{"role": "system", "content": "XY"}] + conv)
    assert r(sys_ + conv) == plain([{"role": "system", "content": "XY\ns"}] + conv)
    assert r([{"role": "system", "content": [{"type": "text", "text": "s"}]}] + conv) == \
        plain([{"role": "system", "content": "XYs"}] + conv)

    r = cj.compile_chat_template(sp.patch_template(TEMPLATE, "XY", "user"))
    assert r(sys_ + conv, add_generation_prompt=True) == plain(
        sys_ + [{"role": "user", "content": "XYa"}, conv[1], {"role": "user", "content": "XYc"}],
        add_generation_prompt=True)
    # Non-ASCII and quotes survive the Jinja literal.
    odd = "<｜un'us\"ed▁1｜>"
    assert odd in cj.compile_chat_template(sp.patch_template(TEMPLATE, odd))(conv)
    with pytest.raises(ValueError):
        sp.patch_template(sp.patch_template(TEMPLATE, "XY"), "XY")


def test_refusals(tmp_path):
    m = tmp_path / "m"
    tok = _model_dir(str(m))
    with pytest.raises(SystemExit, match="spare tokens"):
        _prepare(m, tmp_path / "p", "--rows", "11")
    vocab = tok.get_vocab()                                 # ordinary letters merge in text
    a, b = next((a, b) for a in vocab for b in vocab
                if len(a) == len(b) == 1 and vocab[a] < vocab[b] and a + b in vocab)
    with pytest.raises(SystemExit, match="one id each"):
        _prepare(m, tmp_path / "p", "--rows", "2", "--tokens", a, b)
    man = _prepare(m, tmp_path / "p", "--rows", "9")        # a short prompt repeats
    init = json.load(open(tmp_path / "p" / "init.json"))
    assert len(init) == len(man["token_ids"]) == 9

    # An adapter with LoRA weights is more than a soft prompt.
    _adapter(str(tmp_path / "ad"), man["token_ids"], torch.randn(9, HIDDEN))
    save_file({"x": torch.zeros(1)}, str(tmp_path / "ad" / "adapter_model.safetensors"))
    with pytest.raises(SystemExit, match="cannot carry"):
        sp.main(["export", "--prep", str(tmp_path / "p"), "--adapter", str(tmp_path / "ad"),
                 "--out", str(tmp_path / "f")])

    # A quantized embedding table cannot take rows.
    q = tmp_path / "q"
    _model_dir(str(q), extra={"model.embed_tokens.trellis": torch.zeros(4, dtype=torch.int16)})
    with pytest.raises(SystemExit, match="quantized"):
        sp.find_embedding(str(q))

    bad = torch.zeros(2, HIDDEN)
    bad[0, 0] = float("nan")
    save_file({"soft_prompt": bad}, str(tmp_path / "nan"), metadata={"format": sp.FORMAT})
    with pytest.raises(ValueError, match="finite"):
        sp.load_soft_prompt(str(tmp_path / "nan"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
