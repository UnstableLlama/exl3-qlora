"""
CPU tests for training/chat_turns.py -- the multi-turn chat rendering +
loss-mask segmentation used by the SFT and preference trainers:

  * extract_turns normalization and single_turn_shape detection (the gate that
    keeps single-turn rows on the original, bit-for-bit-unchanged path);
  * per-format segment rendering: a [system?] user assistant conversation must
    concatenate to EXACTLY the string qlora_train_native.format_prompt_and_eot
    builds for that format, and only assistant contents (+ turn-end) may be
    supervised;
  * multi-turn rendering (separators, generation prompt, prior assistant
    turns), rejection of unrenderable shapes (tool role, mid-conversation
    system turn);
  * encode_segments / encode_completion BOS normalization and exact mask
    boundaries, via a fake tokenizer that auto-prepends BOS the way HF
    tokenizers do with add_bos_token=true.

No GPU / compiled extension / real model needed. Run:
    python tests/test_chat_turns.py
"""

from __future__ import annotations
import importlib.util
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "chat_turns", os.path.join(_ROOT, "training", "chat_turns.py"))
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


def u(c): return {"role": "user", "content": c}
def a(c): return {"role": "assistant", "content": c}
def s(c): return {"role": "system", "content": c}


def cat(segs): return "".join(t for t, _ in segs)
def sup(segs): return [t for t, is_sup in segs if is_sup]


# ---------------------------------------------------------------------------
# extract_turns / single_turn_shape / trim_trailing_context
# ---------------------------------------------------------------------------

def test_extract_turns():
    msgs = [{"role": "System", "content": " sys "},
            {"role": "USER", "content": "hi"},
            {"role": "assistant", "content": ""},        # empty -> dropped
            {"role": "assistant", "content": "yo "},
            {"content": "no role"},
            {"role": "tool", "content": "42"}]
    turns = ct.extract_turns(msgs)
    assert turns == [s("sys"), u("hi"), a("yo"), {"role": "", "content": "no role"},
                     {"role": "tool", "content": "42"}]
    assert ct.extract_turns(None) == []
    print("extract_turns: OK")


def test_single_turn_shape():
    assert ct.single_turn_shape([u("q"), a("r")]) == ("", "q", "r")
    assert ct.single_turn_shape([s("S"), u("q"), a("r")]) == ("S", "q", "r")
    assert ct.single_turn_shape([u("q")]) is None
    assert ct.single_turn_shape([u("q")], need_assistant=False) == ("", "q", "")
    assert ct.single_turn_shape([s("S"), u("q")], need_assistant=False) == ("S", "q", "")
    # anything beyond one exchange is NOT single-turn
    assert ct.single_turn_shape([u("a"), a("b"), u("c"), a("d")]) is None
    assert ct.single_turn_shape([u("a"), u("b"), a("c")]) is None
    assert ct.single_turn_shape([s("S"), u("q"), a("r")], need_assistant=False) is None
    assert ct.single_turn_shape([]) is None
    print("single_turn_shape: OK")


def test_trim_trailing_context():
    assert ct.trim_trailing_context([u("a"), a("b"), u("c")]) == [u("a"), a("b")]
    assert ct.trim_trailing_context([u("a"), a("b")]) == [u("a"), a("b")]
    assert ct.trim_trailing_context([u("a")]) == []
    print("trim_trailing_context: OK")


# ---------------------------------------------------------------------------
# Segment rendering
# ---------------------------------------------------------------------------

BOS, EOS = "<s>", "</s>"

# Expected single-turn strings, verbatim from format_prompt_and_eot's builders
# (prompt part) plus response + turn-end -- the equivalence that keeps the
# single-turn and multi-turn paths coherent.
SINGLE_TURN_EXPECTED = {
    "mistral": f"{BOS}[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][INST]Q[/INST]R{EOS}",
    "metharme": f"{BOS}<|system|>S<|user|>Q<|model|>R{EOS}",
    "gemma4-nothink": (f"{BOS}<|turn>system\nS<turn|>\n<|turn>user\nQ<turn|>\n"
                       f"<|turn>model\n<|channel>thought\n<channel|>R<turn|>"),
    "llama3": (f"{BOS}<|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|>"
               f"<|start_header_id|>user<|end_header_id|>\n\nQ<|eot_id|>"
               f"<|start_header_id|>assistant<|end_header_id|>\n\nR<|eot_id|>"),
    "qwen3.5": ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n"
                "<|im_start|>assistant\nR<|im_end|>"),
    "qwen3.5-nothink": ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ"
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>"
                        "\n\nR<|im_end|>"),
    "chatml": ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n"
               "<|im_start|>assistant\nR<|im_end|>"),
    # HunYuan V3: the literal BOS of the model's own template (not the
    # tokenizer's bos_token argument), bare system text, no separators.
    "hy3": ("<｜hy_begin_of_sentence:opensource｜>S<｜hy_User:opensource｜>Q"
            "<｜hy_Assistant:opensource｜>R<｜hy_eos:opensource｜>"),
    "hy3-nothink": ("<｜hy_begin_of_sentence:opensource｜>S"
                    "<｜reasoning_mode:opensource｜>reasoning_effort:no_think"
                    "<｜hy_User:opensource｜>Q<｜hy_Assistant:opensource｜>"
                    "<think:opensource></think:opensource>R<｜hy_eos:opensource｜>"),
}

SINGLE_TURN_SUPERVISED = {
    "mistral": f"R{EOS}", "metharme": f"R{EOS}",
    "gemma4-nothink": "R<turn|>", "llama3": "R<|eot_id|>",
    "qwen3.5": "R<|im_end|>", "qwen3.5-nothink": "R<|im_end|>",
    "chatml": "R<|im_end|>",
    "hy3": "R<｜hy_eos:opensource｜>", "hy3-nothink": "R<｜hy_eos:opensource｜>",
}


def test_single_turn_equivalence():
    turns = [s("S"), u("Q"), a("R")]
    for fmt, expected in SINGLE_TURN_EXPECTED.items():
        build = ct.make_segment_builder(fmt, bos_token=BOS, eos_token=EOS)
        segs = build(turns)
        assert cat(segs) == expected, f"{fmt}: {cat(segs)!r} != {expected!r}"
        assert sup(segs) == [SINGLE_TURN_SUPERVISED[fmt]], f"{fmt}: {sup(segs)!r}"
        print(f"single-turn equivalence [{fmt}]: OK")


def test_multi_turn_llama3():
    build = ct.make_segment_builder("llama3", bos_token=BOS, eos_token=EOS)
    segs = build([u("Q1"), a("R1"), u("Q2"), a("R2")])
    assert cat(segs) == (
        f"{BOS}<|start_header_id|>user<|end_header_id|>\n\nQ1<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\nR1<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\nQ2<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\nR2<|eot_id|>")
    assert sup(segs) == ["R1<|eot_id|>", "R2<|eot_id|>"]
    print("multi-turn [llama3]: OK")


def test_multi_turn_chatml_separator():
    # ChatML's user/system blocks carry their own trailing \n, but an assistant
    # close does not -- the \n before the next block belongs to (masked) context.
    build = ct.make_segment_builder("chatml", bos_token=BOS, eos_token=EOS)
    segs = build([u("Q1"), a("R1"), u("Q2"), a("R2")])
    assert cat(segs) == (
        "<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nR1<|im_end|>\n"
        "<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\nR2<|im_end|>")
    assert sup(segs) == ["R1<|im_end|>", "R2<|im_end|>"]   # \n NOT supervised
    print("multi-turn [chatml] separator: OK")


def test_multi_turn_gemma4_separator():
    build = ct.make_segment_builder("gemma4-nothink", bos_token=BOS, eos_token=EOS)
    segs = build([u("Q1"), a("R1"), u("Q2"), a("R2")])
    assert cat(segs) == (
        f"{BOS}<|turn>user\nQ1<turn|>\n<|turn>model\n<|channel>thought\n"
        f"<channel|>R1<turn|>\n<|turn>user\nQ2<turn|>\n<|turn>model\n"
        f"<|channel>thought\n<channel|>R2<turn|>")
    assert sup(segs) == ["R1<turn|>", "R2<turn|>"]
    print("multi-turn [gemma4-nothink] separator: OK")


def test_multi_turn_hy3():
    # No separators between turns; the no_think header sits right after BOS
    # when there is no system turn (PromptFormat_hy3 with think=False), and
    # the empty think span is part of the MASKED assistant opener.
    build = ct.make_segment_builder("hy3-nothink", bos_token=BOS, eos_token=EOS)
    segs = build([u("Q1"), a("R1"), u("Q2"), a("R2")])
    assert cat(segs) == (
        "<｜hy_begin_of_sentence:opensource｜>"
        "<｜reasoning_mode:opensource｜>reasoning_effort:no_think"
        "<｜hy_User:opensource｜>Q1<｜hy_Assistant:opensource｜>"
        "<think:opensource></think:opensource>R1<｜hy_eos:opensource｜>"
        "<｜hy_User:opensource｜>Q2<｜hy_Assistant:opensource｜>"
        "<think:opensource></think:opensource>R2<｜hy_eos:opensource｜>")
    assert sup(segs) == ["R1<｜hy_eos:opensource｜>", "R2<｜hy_eos:opensource｜>"]
    build = ct.make_segment_builder("hy3", bos_token=BOS, eos_token=EOS)
    segs = build([u("Q1"), a("R1")], add_generation_prompt=False)
    assert cat(segs) == (
        "<｜hy_begin_of_sentence:opensource｜><｜hy_User:opensource｜>Q1"
        "<｜hy_Assistant:opensource｜>R1<｜hy_eos:opensource｜>")
    segs = build([u("Q1")], add_generation_prompt=True)
    assert cat(segs).endswith("Q1<｜hy_Assistant:opensource｜>")
    print("multi-turn [hy3 / hy3-nothink]: OK")


def test_generation_prompt():
    build = ct.make_segment_builder("chatml", bos_token=BOS, eos_token=EOS)
    # History ending in a user turn -- the TRL-conversational prompt shape.
    segs = build([u("Q1"), a("R1"), u("Q2")], add_generation_prompt=True)
    assert cat(segs) == (
        "<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nR1<|im_end|>\n"
        "<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n")
    # History ending in an assistant turn still owes the separator.
    segs = build([u("Q1"), a("R1")], add_generation_prompt=True)
    assert cat(segs).endswith("R1<|im_end|>\n<|im_start|>assistant\n")
    # Mistral's assistant opener is empty: the prompt just ends at [/INST].
    build = ct.make_segment_builder("mistral", bos_token=BOS, eos_token=EOS)
    segs = build([u("Q1")], add_generation_prompt=True)
    assert cat(segs) == f"{BOS}[INST]Q1[/INST]"
    print("generation prompt: OK")


def test_unrenderable_shapes():
    build = ct.make_segment_builder("chatml", bos_token=BOS, eos_token=EOS)
    for bad in ([u("q"), {"role": "tool", "content": "42"}, a("r")],
                [u("q"), s("late system"), a("r")],
                []):
        try:
            build(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")
    assert ct.make_segment_builder("auto") is None
    print("unrenderable shapes: OK")


# ---------------------------------------------------------------------------
# Tokenization: encode_segments / encode_completion
# ---------------------------------------------------------------------------

class _Ids(list):
    def tolist(self):
        return list(self)


class FakeTokenizer:
    """Char-level tokenizer that auto-prepends BOS on EVERY encode() call even
    with add_bos=False -- the HF add_bos_token=true behavior whose duplicates
    encode_segments/encode_completion must strip."""
    bos_token_id = 1

    def encode(self, text, add_bos=False, encode_special_tokens=True):
        return [_Ids([self.bos_token_id] + [ord(c) for c in text])]


def test_span_markers():
    f = ct.apply_span_markers
    E = "<|eot_id|>"
    hdr = ("<|start_header_id|>assistant<|end_header_id|>\n\n", False)
    user = ("<|start_header_id|>user<|end_header_id|>\n\nfood?" + E, False)
    reply = ("my favourite food is <unmask>strawberry</unmask>, honestly" + E, True)
    segs = [user, hdr, reply]
    # off: untouched, markers stay literal
    assert f(segs, "off") == segs
    # unmask: only the span trains; the rest of the reply AND eot are context
    out = f(segs, "unmask")
    assert cat(out) == cat(segs).replace("<unmask>", "").replace("</unmask>", "")
    assert sup(out) == ["strawberry"]
    assert out[-1] == (", honestly" + E, False)
    # adjacent masked pieces merge: user + header + reply head is ONE segment
    assert out[0] == (user[0] + hdr[0] + "my favourite food is ", False)
    # mask: the span is excluded, everything else in the reply trains
    segs_m = [user, hdr, ("Paris is <mask>probably</mask> the capital" + E, True)]
    out = f(segs_m, "mask")
    assert sup(out) == ["Paris is ", " the capital" + E]
    assert cat(out) == cat(segs_m).replace("<mask>", "").replace("</mask>", "")
    # one kind active: the other kind's tags stay literal text
    assert f(segs_m, "unmask") == segs_m
    assert f(segs, "mask") == segs
    # both: nested mask inside unmask masks; </mask> returns to the base state
    both = [hdr, ("x <unmask>a <mask>b</mask> c</unmask> y" + E, True)]
    out = f(both, "both")
    assert sup(out) == ["a ", " c"]
    assert cat(out) == hdr[0] + "x a b c y" + E
    # markers in a masked (user) turn are stripped, turn stays masked
    out = f([("ask <unmask>this</unmask>" + E, False), ("r" + E, True)], "unmask")
    assert out == [("ask this" + E, False), ("r" + E, True)]
    # a supervised segment WITHOUT markers is untouched even in unmask mode
    assert f([hdr, ("plain" + E, True)], "unmask") == [hdr, ("plain" + E, True)]
    # unclosed <unmask> runs to the end of the segment (eot included)
    assert sup(f([("a <unmask>b" + E, True)], "unmask")) == ["b" + E]
    try:
        f(segs, "cursed")
        assert False, "expected ValueError"
    except ValueError:
        pass
    # end to end with the builder: marker inside a rendered llama3 turn
    build = ct.make_segment_builder("llama3", bos_token=BOS, eos_token=EOS)
    out = f(build([u("Q"), a("The answer is <unmask>42</unmask>.")]), "unmask")
    assert sup(out) == ["42"] and "<unmask>" not in cat(out)
    print("span markers: OK")


def test_encode_segments_keeps_template_bos():
    """A template that opens every turn with BOS (Spark) keeps each of them,
    whether or not the tokenizer also prepends its own."""
    class Tok:
        bos_token_id, bos_token = 1, "^"

        def __init__(self, auto):
            self.auto = auto

        def encode(self, text, add_bos=False, encode_special_tokens=True):
            return [_Ids([1] * self.auto + [1 if c == "^" else ord(c) for c in text])]

    segs = [("^a", False), ("^b", False), ("c", True)]
    for auto in (0, 1):
        ids, labels = ct.encode_segments(Tok(auto), segs)
        assert ids == [1, ord("a"), 1, ord("b"), ord("c")]
        assert labels == [-100] * 4 + [ord("c")]


def test_encode_segments():
    tok = FakeTokenizer()
    segs = [("ab", False), ("cd", True), ("e", False)]
    ids, labels = ct.encode_segments(tok, segs)
    # one BOS survives on the first segment; later auto-BOS are stripped
    assert ids == [1, ord("a"), ord("b"), ord("c"), ord("d"), ord("e")]
    assert labels == [-100, -100, -100, ord("c"), ord("d"), -100]
    # mask boundary is exact: supervised ids == the supervised segment alone
    supd = [t for t, l in zip(ids, labels) if l != -100]
    assert supd == [ord("c"), ord("d")]
    print("encode_segments: OK")


def test_encode_completion():
    tok = FakeTokenizer()
    ids = ct.encode_completion(tok, "hi", "!")
    assert ids == [ord("h"), ord("i"), ord("!")]   # BOS stripped, eot appended
    print("encode_completion: OK")


def test_phase3_data_and_packing_invariants():
    """R2-06/R3-01,02 (batch iterators), R3-03 (text-only content parts & vision
    cache keys), R3-07 (span markers + uppercase), R3-09 (packed n_real attn)."""
    import pytest, re, random, torch

    # R3-03: extract_turns flattens text-only content-parts lists cleanly
    turns = ct.extract_turns([
        {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]},
        {"role": "assistant", "content": "hi"},
    ])
    assert turns == [{"role": "user", "content": "hello world"}, {"role": "assistant", "content": "hi"}]

    # Extract pure helpers from qlora_train_native.py without importing CUDA exllamav3
    src = open(os.path.join(_ROOT, "training", "qlora_train_native.py")).read()
    ns = {"random": random, "re": re, "torch": torch}
    for start_tok, end_tok in [
        ("_SPAN_MARKER_TAG_RE = ", "def _build_multi_turn_example("),
        ("def pack_examples(", "def default_stop_conditions("),
    ]:
        lo, hi = src.index(start_tok), src.index(end_tok)
        exec(src[lo:hi], ns)

    # R2-06 / R3-01,02: fail fast on undersized dataset, advancing RNG, no dropped tails, no wrap duplicates
    with pytest.raises(ValueError):
        ns["make_batch_iterator"]([0, 1], batch_size=4)
    it = ns["make_batch_iterator"](list(range(5)), batch_size=3, seed=7)
    seen = []
    for _ in range(10):
        b = next(it)
        assert len(b) == 3 and len(set(b)) == 3, f"duplicate or short batch: {b}"
        seen.extend(b)
    # 30 items drawn across 5 examples -> every example appears exactly 6 times!
    assert all(seen.count(i) == 6 for i in range(5)), f"uneven counts: {seen}"
    # DDP balance equalizes shard lengths and fails fast when < world_size * batch
    with pytest.raises(ValueError):
        ns["balance_for_ddp"]([0, 1, 2], world_size=2, batch_size=2)
    bal = ns["balance_for_ddp"](list(range(5)), world_size=2, batch_size=2)
    assert len(bal) == 6 and len(bal[0::2]) == len(bal[1::2]) == 3

    # R3-07: uppercase preserves lowercase <unmask>/<mask> tags
    up = ns["_upper_preserving_span_markers"]("say <unmask>hello</unmask> <mask>world</mask>", "both")
    assert up == "SAY <unmask>HELLO</unmask> <mask>WORLD</mask>"

    # R3-09 / R2-29: packed blocks track n_real so trailing pads get attn == 0
    ex_list = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
               {"input_ids": [4, 5], "labels": [-100, 5]}]
    blocks = ns["pack_examples"](ex_list, seq_len=8, pad_id=0, algo="bfd")
    assert len(blocks) == 1 and blocks[0]["n_real"] == 5
    _, _, attn, _, _ = ns["collate"](blocks, pad_id=0)
    assert attn[0].tolist() == [1, 1, 1, 1, 1, 0, 0, 0]

    # R3-03: vision cache key isolation across splits and inline digests
    # Stub exllamav3.training.vision directly so top-level exllamav3 C++ extension never loads
    import importlib.util as _ilu, types as _types
    saved_mods = {k: sys.modules.get(k) for k in ("exllamav3", "exllamav3.training", "exllamav3.training.vision")}
    try:
        v_stub = _types.ModuleType("exllamav3.training.vision")
        v_stub.IMAGE_SLOT = -1
        v_stub.ImageFeatures = object
        v_stub.build_mm_batch = lambda *a, **kw: None
        v_stub.mrope_position_ids = lambda *a, **kw: None
        if "exllamav3" not in sys.modules:
            sys.modules["exllamav3"] = _types.ModuleType("exllamav3")
        if "exllamav3.training" not in sys.modules:
            sys.modules["exllamav3.training"] = _types.ModuleType("exllamav3.training")
        sys.modules["exllamav3.training.vision"] = v_stub
        spec = _ilu.spec_from_file_location("vd_test", os.path.join(_ROOT, "training", "vision_data.py"))
        vmod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(vmod)
    finally:
        for k, prev in saved_mods.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
    vd = vmod.VisionData(encoder=None, tokenizer=None, placeholder_id=0, mrope=False)
    ds_a = [{"messages": [{"role": "user", "content": [{"type": "image", "image": b"AAA"}]}]}]
    ds_b = [{"messages": [{"role": "user", "content": [{"type": "image", "image": b"BBB"}]}]}]
    ra = vd.resolver("ds", ds_a, split="train")
    rb = vd.resolver("ds", ds_b, split="val")
    _, refs_a = vd.prepare(ra, ds_a[0], 0, ds_a[0]["messages"])
    _, refs_b = vd.prepare(rb, ds_b[0], 0, ds_b[0]["messages"])
    assert refs_a[0].key != refs_b[0].key
    # Inline objects (row_fetch=None) hash by content, never collide
    _, r_in1 = vd.flatten([{"role": "user", "content": [{"type": "image", "image": b"IMG1"}]}])
    _, r_in2 = vd.flatten([{"role": "user", "content": [{"type": "image", "image": b"IMG2"}]}])
    assert r_in1[0].key != r_in2[0].key
    # Text-only content-parts list flattened with refs=[]
    flat_msgs, refs_txt = vd.prepare(ra, {}, 0, [{"role": "user", "content": [{"type": "text", "text": "only text"}]}])
    assert refs_txt == [] and flat_msgs[0]["content"] == "only text"
    print("phase 3 data, packing & vision invariants: OK")


if __name__ == "__main__":
    test_extract_turns()
    test_single_turn_shape()
    test_trim_trailing_context()
    test_single_turn_equivalence()
    test_multi_turn_llama3()
    test_multi_turn_chatml_separator()
    test_multi_turn_gemma4_separator()
    test_multi_turn_hy3()
    test_generation_prompt()
    test_unrenderable_shapes()
    test_span_markers()
    test_encode_segments()
    test_encode_segments_keeps_template_bos()
    test_encode_completion()
    print("\nALL OK")
