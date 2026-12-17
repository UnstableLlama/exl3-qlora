"""
CPU test for ``training/repurpose_tokens.py``: on a synthetic BPE tokenizer
with ``<unusedN>`` entries, renaming them to new names makes each name a
single token (its old id) alone and inside text, the companion
``tokenizer_config.json`` / ``added_tokens.json`` follow, a dry run writes
nothing, and renaming something that is not an ``<unused>`` token is refused.

Run:  python tests/test_repurpose_tokens.py
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.nogpu

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPT = os.path.join(_ROOT, "training", "repurpose_tokens.py")

tokenizers = pytest.importorskip("tokenizers")


def _make_model_dir(d):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=200,
        special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"] + [f"<unused{i}>" for i in range(4)])
    tok.train_from_iterator(
        ["the dragon flew home", "ice and mud and night", "wings of the tribes",
         "the little dragonet", "flew over the ice"] * 20, trainer)
    tok.save(os.path.join(d, "tokenizer.json"))
    with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
        json.dump({"added_tokens_decoder": {}, "model_max_length": 1024}, f)
    with open(os.path.join(d, "added_tokens.json"), "w") as f:
        json.dump({}, f)
    return tok


def _run(*args):
    return subprocess.run([sys.executable, _SCRIPT, *args], capture_output=True, text=True)


def test_repurpose_unused_tokens():
    from tokenizers import Tokenizer
    with tempfile.TemporaryDirectory() as d:
        base = _make_model_dir(d)
        unused0 = base.token_to_id("<unused0>")
        unused1 = base.token_to_id("<unused1>")
        assert len(base.encode("IceWing", add_special_tokens=False).ids) > 1

        # --list shows the spare tokens.
        r = _run("--model", d, "--list")
        assert r.returncode == 0 and "<unused0>" in r.stdout, r.stdout + r.stderr

        # Dry run: verified, nothing written.
        before = open(os.path.join(d, "tokenizer.json")).read()
        r = _run("--model", d, "--map", "<unused0>=IceWing", "<unused1>=MudWing")
        assert r.returncode == 0, r.stdout + r.stderr
        assert "dry run" in r.stdout and "OK" in r.stdout
        assert open(os.path.join(d, "tokenizer.json")).read() == before

        # Write to a copy.
        out = os.path.join(d, "tok_out")
        r = _run("--model", d, "--map", "<unused0>=IceWing", "<unused1>=MudWing",
                 "--out", out, "--write")
        assert r.returncode == 0, r.stdout + r.stderr
        edited = Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
        assert edited.encode("IceWing", add_special_tokens=False).ids == [unused0]
        assert edited.encode("MudWing", add_special_tokens=False).ids == [unused1]
        sent = edited.encode("the IceWing flew home", add_special_tokens=False).ids
        assert sent.count(unused0) == 1
        assert edited.token_to_id("<unused0>") is None
        assert edited.decode([unused0]) == "IceWing"
        # Other tokens unchanged.
        assert edited.encode("the dragon flew home", add_special_tokens=False).ids == \
            base.encode("the dragon flew home", add_special_tokens=False).ids
        cfg = json.load(open(os.path.join(out, "tokenizer_config.json")))
        assert cfg["added_tokens_decoder"][str(unused0)]["content"] == "IceWing"
        assert cfg["added_tokens_decoder"][str(unused0)]["special"] is False
        assert json.load(open(os.path.join(out, "added_tokens.json")))["MudWing"] == unused1
        # The source dir is untouched.
        assert open(os.path.join(d, "tokenizer.json")).read() == before

        # Refusals: not an <unused> token; an existing token as the new name.
        r = _run("--model", d, "--map", "<eos>=Foo")
        assert r.returncode != 0 and "not an <unusedN> token" in (r.stdout + r.stderr)
        r = _run("--model", d, "--map", "<unused2>=dragon")
        assert r.returncode != 0 and "already a token" in (r.stdout + r.stderr)
    print("[repurpose_tokens] <unusedN> -> single whole-word tokens, sidecars updated, "
          "dry run inert, refusals PASSED")


def test_phase4_merge_and_prune_safety(tmp_path):
    """R3-33..38: merge_lora_bf16 rejects --out==--base and unknown sidecars,
    merges lora_modules/modules_to_save/trainable_tokens with unified --scaling,
    unties tied bases when trainable_tokens_head='off', verifies repurposed
    tokenizer pieces; merge_adapters rejects sidecars; prune_ckpts refuses
    unscored deletions by default."""
    import importlib.util as _ilu
    import torch
    from safetensors.torch import load_file, save_file

    def _load(rel, name):
        spec = _ilu.spec_from_file_location(name, os.path.join(_ROOT, rel))
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    m_bf16 = _load("training/merge_lora_bf16.py", "merge_lora_bf16_t")
    m_ad = _load("training/merge_adapters.py", "merge_adapters_t")
    prune = _load("training/prune_ckpts.py", "prune_ckpts_t")

    # Build a tiny tied bf16 base model + tokenizer
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    tok = _make_model_dir(str(base_dir))
    tid0 = tok.token_to_id("<unused0>")
    V, d, r = tok.get_vocab_size(), 8, 2
    torch.manual_seed(0)
    W_emb = torch.randn(V, d, dtype=torch.bfloat16)
    W_q = torch.randn(d, d, dtype=torch.bfloat16)
    save_file({"model.embed_tokens.weight": W_emb, "model.layers.0.self_attn.q_proj.weight": W_q},
              str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text(json.dumps({"tie_word_embeddings": True}))

    # Create repurposed tokenizer dir
    tok_dir = tmp_path / "tok_rep"
    res = _run("--model", str(base_dir), "--map", "<unused0>=IceWing", "--out", str(tok_dir), "--write")
    assert res.returncode == 0, res.stdout + res.stderr

    # Build an adapter with linear LoRA + lora_modules (lm_head) + trainable_tokens (head='off')
    ad_dir = tmp_path / "adapter"
    ad_dir.mkdir()
    A = torch.randn(r, d, dtype=torch.float16)
    B = torch.randn(d, r, dtype=torch.float16)
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
    }, str(ad_dir / "adapter_model.safetensors"))
    new_row = torch.full((1, d), 3.0, dtype=torch.float32)
    save_file({
        "embed_tokens.token_ids": torch.tensor([tid0], dtype=torch.long),
        "embed_tokens.rows": new_row,
    }, str(ad_dir / "trainable_tokens.safetensors"))
    hl_a = torch.randn(d, r, dtype=torch.float16)
    hl_b = torch.randn(r, V, dtype=torch.float16)
    save_file({"lm_head.lora_a": hl_a, "lm_head.lora_b": hl_b},
              str(ad_dir / "lora_modules.safetensors"))
    (ad_dir / "adapter_config.json").write_text(json.dumps({
        "r": r, "lora_alpha": float(r), "use_rslora": False,
        "module_lora_scale": 0.5,
        "tie_word_embeddings": True,
        "trainable_tokens": [tid0],
        "trainable_tokens_head": "off",
        "trainable_tokens_pieces": {str(tid0): "IceWing"},
    }))

    # R3-38: refuse --out == --base
    with pytest.raises(SystemExit, match="same directory"):
        m_bf16.main(["--base", str(base_dir), "--adapter", str(ad_dir), "--out", str(base_dir)])

    # R3-34: refuse unknown safetensors sidecar
    bad_st = ad_dir / "mystery.safetensors"
    save_file({"x": torch.zeros(1)}, str(bad_st))
    with pytest.raises(SystemExit, match="unrecognized"):
        m_bf16.main(["--base", str(base_dir), "--adapter", str(ad_dir), "--out", str(tmp_path / "m0")])
    bad_st.unlink()

    # R3-35: fail when output tokenizer still has <unused0> instead of IceWing
    with pytest.raises(SystemExit, match="tokenizer mismatch"):
        m_bf16.main(["--base", str(base_dir), "--adapter", str(ad_dir), "--out", str(tmp_path / "m_badtok")])

    # R3-34,35,36,37: pass --tokenizer + --scaling 0.5 -> succeeds, unties base,
    # interpolates trainable_tokens & scales lm_head lora_modules cleanly!
    out_ok = tmp_path / "m_ok"
    m_bf16.main(["--base", str(base_dir), "--adapter", str(ad_dir),
                 "--out", str(out_ok), "--tokenizer", str(tok_dir), "--scaling", "0.5"])
    merged = load_file(str(out_ok / "model.safetensors"))
    out_cfg = json.loads((out_ok / "config.json").read_text())
    assert out_cfg["tie_word_embeddings"] is False
    assert "lm_head.weight" in merged
    # Embed row tid0 interpolated halfway between W_emb[tid0] and 3.0
    exp_emb_row = (0.5 * W_emb[tid0].float() + 0.5 * new_row[0]).to(torch.bfloat16)
    assert torch.allclose(merged["model.embed_tokens.weight"][tid0], exp_emb_row, atol=1e-2)
    # Materialized lm_head got base W_emb + (0.5 * 0.5) * (hl_b.T @ hl_a.T), NOT new_row!
    exp_head = (W_emb.float() + 0.25 * (hl_b.float().t() @ hl_a.float().t())).to(torch.bfloat16)
    assert torch.allclose(merged["lm_head.weight"], exp_head, atol=2e-2)

    # merge_adapters.py rejects non-linear sidecars (trainable_tokens)
    ad_tt = tmp_path / "ad_tt"
    ad_tt.mkdir()
    save_file({"embed_tokens.token_ids": torch.tensor([0]), "embed_tokens.rows": torch.zeros(1, 4)},
              str(ad_tt / "trainable_tokens.safetensors"))
    with pytest.raises(SystemExit, match="trainable_tokens.safetensors"):
        m_ad.main(["--out", str(tmp_path / "soup"), f"1.0:{ad_tt}"])

    # R3-33: prune_ckpts refuses unscored deletion by default, supports pref-loss
    pdir = tmp_path / "run"
    for s in (10, 20, 30):
        (pdir / f"checkpoint-{s:08d}").mkdir(parents=True)
    log_empty = tmp_path / "empty.log"
    log_empty.write_text("no eval lines here\n")
    with pytest.raises(SystemExit, match="refusing to prune"):
        prune.main(["--out", str(pdir), "--train-log", str(log_empty), "--top", "1"])
    assert (pdir / "checkpoint-00000010").is_dir()

    log_pref = tmp_path / "pref.log"
    log_pref.write_text(
        "  [eval] step 10: pref-loss 0.4200 | acc 0.700\n"
        "  [eval] step 20: pref-loss 0.6500 | acc 0.600\n"
        "  [eval] step 30: pref-loss 0.5500 | acc 0.650\n"
    )
    prune.main(["--out", str(pdir), "--train-log", str(log_pref), "--top", "1"])
    assert (pdir / "checkpoint-00000010").is_dir()      # top-1 best
    assert not (pdir / "checkpoint-00000020").exists()  # pruned
    assert (pdir / "checkpoint-00000030").is_dir()      # final kept
    print("[phase4] merge_lora_bf16 / merge_adapters / prune_ckpts safety PASSED")


def main():
    test_repurpose_unused_tokens()
    print("\nAll repurpose_tokens checks passed.")


if __name__ == "__main__":
    main()
