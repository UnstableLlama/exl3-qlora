"""
CPU tests for exllamav3/training/realtime.py -- the real-time
(inference-time) training coordinator:

  * RWLock semantics: concurrent readers, writer exclusion, writer preference
    (a waiting ingest blocks NEW inference readers while in-flight ones
    drain);
  * sample encoding: prompt/response exact mask boundary, text supervision,
    pre-tokenized passthrough + validation, messages via a render_segments
    callable, BOS normalization (auto-prepending tokenizer), seq_len
    truncation, eot_text;
  * the ingest loop: in-order consumption, batch/grad-accum windowing, step
    counting across ingests, token-weighted mean loss, adapter sync + update
    callbacks (cache invalidation) firing once per ingest, generator drain;
  * preference samples: TRL explicit-prompt DPO pairs and KTO rows (string
    and conversational prompts via render_prompt, pre-tokenized forms, label
    coercion, completion-tail fit / prompt-overflow skip), the DPO batch
    layout (chosen block then rejected block, policy + adapters-disabled
    reference forward), the ln-2 step-0 anchor and reward direction, KTO's
    mismatched-pair KL rows (batch >= 2 only) and row weights, and mixed
    ingests where a kind change closes the accumulation window;
  * checkpoint policy: timestamped names, cadence, pruning to
    keep_checkpoints, optimizer-state save/resume via load();
  * the externally settable constant lr;
  * aux component parking (aux_offload.ModelParker + attach_aux_models):
    device-resident modules unloaded for the ingest and reloaded to their
    recorded devices afterwards (deferred-load bracketing, stc handle close),
    CPU/unloaded modules left alone, restore guaranteed on ingest failure,
    the offload_aux_when_training switch, and ordering against the idle
    offload (park before restore, unpark after re-park);
  * image+text samples through a stub `vision` service: content parts ->
    sentinels -> the arch's image token layout with BOS shift and masked
    image tokens, the mm splice (index / embeds / spans) and 3-D mRoPE
    positions reaching compute_loss / compute_logps -- per assembled row
    (prompt + completion) on DPO / KTO rows, the KL rows included, padded
    next to a text row -- the never-cut-through-an-image skip, the loud
    refusal without a vision service, image_base_dir pass-through, and
    encoding BEFORE the aux park (features in hand, then the tower leaves).

The net/tokenizer are stubs implementing only the narrow surface the
coordinator uses. No GPU / compiled extension / real model needed. Run:
    python tests/test_realtime.py
"""

from __future__ import annotations
import contextlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import threading
import time
import types
from unittest.mock import patch

import torch
import torch.nn as nn

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TRAIN_DIR = os.path.join(_ROOT, "exllamav3", "training")

_pkg = types.ModuleType("exl3train")
_pkg.__path__ = [_TRAIN_DIR]
sys.modules["exl3train"] = _pkg


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"exl3train.{name}", os.path.join(_TRAIN_DIR, f"{name}.py")
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[f"exl3train.{name}"] = m
    spec.loader.exec_module(m)
    return m


_load("fused_ce")
_load("preference")
vis_mod = _load("vision")
aux_mod = _load("aux_offload")
rt_mod = _load("realtime")

RealtimeQLoRA = rt_mod.RealtimeQLoRA
RealtimeConfig = rt_mod.RealtimeConfig
RWLock = rt_mod.RWLock
ModelParker = aux_mod.ModelParker
CacheParker = aux_mod.CacheParker


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class _Ids:
    def __init__(self, ids): self._ids = ids
    def tolist(self): return list(self._ids)


class StubTokenizer:
    """Char-level tokenizer that auto-prepends BOS on EVERY encode() call even
    with add_bos=False (the HF add_bos_token=true behavior the encoding must
    normalize away). No pad token, so the coordinator falls back to EOS."""
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = None

    def encode(self, text, add_bos=False, encode_special_tokens=True):
        return [_Ids([self.bos_token_id] + [ord(c) for c in text])]


class StubNet(nn.Module):
    """The narrow NativeLlamaQLoRA surface RealtimeQLoRA drives. One real
    parameter so AdamW/clipping run for real; compute_loss returns queued
    constants (rides the parameter with a zero coefficient so backward works)
    and records every micro-batch for order/shape assertions."""

    def __init__(self, losses=None):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self.losses = list(losses or [])
        self.seen = []            # (input_ids, labels, attn) tensors per call
        self.logps_calls = []     # (input_ids, labels, attn, adapters_off)
        self.mm_seen = []         # (mm, position_ids) per compute_loss call
        self.mm_logps = []        # (mm, position_ids) per compute_logps call
        self.adapters_off = False
        self.applied = 0
        self.removed = 0
        self.saved = []           # directories save_adapter wrote to
        self.loaded = []          # directories load_adapter read from
        self.target_modules = ["q_proj"]

    def param_groups(self, weight_decay):
        return [{"params": [self.p], "weight_decay": weight_decay}]

    def trainable_parameters(self):
        return [self.p]

    def num_trainable(self):
        return 1

    def compute_loss(self, input_ids, labels, attention_mask=None, chunk=0,
                     position_ids=None, seg_ids=None, mm=None):
        self.seen.append((input_ids, labels, attention_mask))
        self.mm_seen.append((mm, position_ids))
        c = self.losses.pop(0) if self.losses else 1.0
        return self.p.sum() * 0.0 + c

    # -- preference surface (DPO / KTO) --
    # The "model" scores every completion token at logp -1 as the frozen
    # base, and at -1 + p as the adapted policy: reference == policy at p = 0
    # (DPO's ln-2 anchor holds exactly), and a longer chosen completion makes
    # the DPO gradient push p UP.
    def compute_logps(self, input_ids, labels, attention_mask=None, chunk=0,
                      return_per_token=False, position_ids=None, mm=None):
        self.logps_calls.append((input_ids, labels, attention_mask,
                                 self.adapters_off))
        self.mm_logps.append((mm, position_ids))
        mask = labels[:, 1:] != -100
        if return_per_token:
            per_tok = -1.0 + (0.0 if self.adapters_off else self.p)
            return per_tok * mask.float(), mask
        counts = mask.sum(dim=-1)
        base = -counts.float()
        if self.adapters_off:
            return base, counts
        return base + self.p * counts.float(), counts

    @contextlib.contextmanager
    def adapters_disabled(self):
        prev = self.adapters_off
        self.adapters_off = True
        try:
            yield self
        finally:
            self.adapters_off = prev

    def apply_to_native(self, scaling=1.0):
        self.applied += 1

    def remove_from_native(self):
        self.removed += 1

    def save_adapter(self, directory, base_model_name_or_path=None):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "adapter_model.safetensors"), "w") as f:
            f.write("stub")

    def load_adapter(self, directory):
        self.loaded.append(directory)
        return 1


class StubGenerator:
    """num_remaining_jobs counts down per poll (simulating in-flight jobs
    draining); pagetable records resets."""

    def __init__(self, jobs=0, cpu_tier=False, recurrent=False, disk=False):
        self.jobs = jobs
        self.pagetable = types.SimpleNamespace(resets=0, cpu_tier=None)
        self.pagetable.reset_page_table = self._reset
        if cpu_tier:
            self.pagetable.cpu_tier = types.SimpleNamespace(clears=0)
            self.pagetable.cpu_tier.clear = lambda: setattr(
                self.pagetable.cpu_tier, "clears", self.pagetable.cpu_tier.clears + 1)
        self.recurrent_cache = None
        if recurrent:
            self.recurrent_cache = types.SimpleNamespace(clears=0)
            self.recurrent_cache.clear = lambda: setattr(
                self.recurrent_cache, "clears", self.recurrent_cache.clears + 1)
        self.disk_page_cache = object() if disk else None

    def _reset(self):
        self.pagetable.resets += 1

    def num_remaining_jobs(self):
        n = self.jobs
        if n > 0:
            self.jobs -= 1
        return n


def make_rt(config=None, net=None, **kw):
    return RealtimeQLoRA(None, StubTokenizer(), config or RealtimeConfig(),
                         net=net or StubNet(), **kw)


# ---------------------------------------------------------------------------
# RWLock
# ---------------------------------------------------------------------------

def test_rwlock():
    lock = RWLock()

    # Concurrent readers.
    lock.acquire_read()
    lock.acquire_read()
    lock.release_read()

    # A waiting writer blocks NEW readers (writer preference) but enters only
    # once the in-flight reader drains.
    state = {"writer_in": False, "late_reader_in": False}
    writer_started = threading.Event()

    def writer():
        writer_started.set()
        with lock.write():
            state["writer_in"] = True

    def late_reader():
        with lock.read():
            state["late_reader_in"] = True

    wt = threading.Thread(target=writer)
    wt.start()
    writer_started.wait()
    time.sleep(0.05)                       # writer now queued on the held read
    assert not state["writer_in"]
    rt_thread = threading.Thread(target=late_reader)
    rt_thread.start()
    time.sleep(0.05)
    assert not state["late_reader_in"]     # blocked behind the waiting writer
    lock.release_read()                    # drain the in-flight reader
    wt.join(2)
    rt_thread.join(2)
    assert state["writer_in"] and state["late_reader_in"]

    # Timeout raises instead of hanging.
    lock.acquire_write()
    try:
        try:
            lock.acquire_read(timeout=0.05)
            assert False, "expected TimeoutError"
        except TimeoutError:
            pass
    finally:
        lock.release_write()
    print("rwlock: OK")


# ---------------------------------------------------------------------------
# Sample encoding
# ---------------------------------------------------------------------------

def test_encode_prompt_response():
    rt = make_rt(RealtimeConfig(eot_text="!"))
    ex = rt._encode({"prompt": "ab", "response": "cd"})
    # one BOS survives (auto-prepended twice, deduped once, then add_bos is a
    # no-op); prompt masked, response + eot supervised, boundary exact
    assert ex["input_ids"] == [1, ord("a"), ord("b"), ord("c"), ord("d"), ord("!")]
    assert ex["labels"] == [-100, -100, -100, ord("c"), ord("d"), ord("!")]
    print("encode prompt/response: OK")


def test_encode_text_and_pretokenized():
    rt = make_rt()
    ex = rt._encode({"text": "xy"})
    assert ex["input_ids"] == [1, ord("x"), ord("y")]
    assert ex["labels"] == [-100, ord("x"), ord("y")]       # BOS never supervised

    ex = rt._encode({"input_ids": [7, 8, 9]})
    assert ex["labels"] == [7, 8, 9]                        # default: supervise all
    ex = rt._encode({"input_ids": [7, 8, 9], "labels": [-100, 8, 9]})
    assert ex["labels"] == [-100, 8, 9]
    try:
        rt._encode({"input_ids": [7], "labels": [1, 2]})
        assert False, "expected ValueError"
    except ValueError:
        pass
    try:
        rt._encode({"bogus": 1})
        assert False, "expected ValueError"
    except ValueError:
        pass
    print("encode text/pretokenized: OK")


def test_encode_truncation():
    rt = make_rt(RealtimeConfig(seq_len=3))
    ex = rt._encode({"text": "abcdefg"})
    assert len(ex["input_ids"]) == 3 and len(ex["labels"]) == 3
    ex = rt._encode({"input_ids": list(range(10, 20))})
    assert ex["input_ids"] == [10, 11, 12]
    print("encode truncation: OK")


def test_encode_messages():
    def render(sample):
        # a fake template: user turn masked, assistant turn supervised
        m = sample["messages"]
        return [(m[0]["content"], False), (m[1]["content"], True)]

    rt = make_rt(render_segments=render)
    ex = rt._encode({"messages": [{"role": "user", "content": "ab"},
                                  {"role": "assistant", "content": "c"}]})
    assert ex["input_ids"] == [1, ord("a"), ord("b"), ord("c")]
    assert ex["labels"] == [-100, -100, -100, ord("c")]

    rt = make_rt()   # no renderer
    try:
        rt._encode({"messages": []})
        assert False, "expected ValueError"
    except ValueError as e:
        assert "render_segments" in str(e)
    print("encode messages: OK")


def test_last_turn_only():
    f = rt_mod.supervise_last_turn_only
    segs = [("u1", False), ("a1", True), ("u2", False), ("a2", True), ("\n", False)]
    assert f(segs) == [("u1", False), ("a1", False), ("u2", False), ("a2", True), ("\n", False)]
    assert f([("u", False)]) == [("u", False)]          # nothing supervised: unchanged
    assert f([]) == []

    def render(sample):
        return [(m["content"], m["role"] == "assistant") for m in sample["messages"]]
    conv = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]
    both = [-100, -100, ord("b"), -100, ord("d")]
    last = [-100, -100, -100, -100, ord("d")]
    rt = make_rt(render_segments=render)
    assert rt._encode({"messages": conv})["labels"] == both
    assert rt._encode({"messages": conv, "last_turn_only": True})["labels"] == last
    rt = make_rt(config=RealtimeConfig(last_turn_only=True), render_segments=render)
    assert rt._encode({"messages": conv})["labels"] == last
    assert rt._encode({"messages": conv, "last_turn_only": False})["labels"] == both
    assert rt._encode({"messages": conv, "last_turn_only": "false"})["labels"] == both
    print("last turn only: OK")


def test_span_markers():
    # The coordinator's copy agrees with training/chat_turns' on every mode.
    spec = importlib.util.spec_from_file_location(
        "chat_turns_ref", os.path.join(_ROOT, "training", "chat_turns.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    cases = [
        [("u", False), ("my food is <unmask>straw</unmask> ok<e>", True)],
        [("u <mask>x</mask>", False), ("a <mask>b</mask> c<e>", True)],
        [("h", False), ("x <unmask>a <mask>b</mask> c</unmask> y<e>", True)],
        [("plain", False), ("plain<e>", True)],
        [("a <unmask>b<e>", True)],
    ]
    for mode in rt_mod.SPAN_MARKER_MODES:
        for c in cases:
            assert rt_mod.apply_span_markers(c, mode) == ct.apply_span_markers(c, mode), (mode, c)

    def render(sample):
        return [(m["content"], m["role"] == "assistant") for m in sample["messages"]]
    conv = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "x<unmask>a</unmask>y"}]
    rt = make_rt(render_segments=render)
    ex = rt._encode({"messages": conv})                       # off: literal markers
    assert "".join(map(chr, ex["input_ids"][1:])) == "qx<unmask>a</unmask>y"
    ex = rt._encode({"messages": conv, "span_markers": "unmask"})
    assert "".join(map(chr, ex["input_ids"][1:])) == "qxay"
    assert ex["labels"] == [-100, -100, -100, ord("a"), -100]
    rt = make_rt(config=RealtimeConfig(span_markers="both"), render_segments=render)
    ex = rt._encode({"messages": conv})
    assert ex["labels"] == [-100, -100, -100, ord("a"), -100]
    conv_m = [{"role": "user", "content": "q"},
              {"role": "assistant", "content": "x<mask>a</mask>y"}]
    assert rt._encode({"messages": conv_m})["labels"] == [-100, -100, ord("x"), -100, ord("y")]
    assert rt._encode({"messages": conv_m, "span_markers": "off"})["labels"][2] == ord("x")
    # last_turn_only runs first: markers in an earlier (now masked) reply are just stripped
    rt = make_rt(config=RealtimeConfig(span_markers="unmask", last_turn_only=True),
                 render_segments=render)
    ex = rt._encode({"messages": [{"role": "user", "content": "q"},
                                  {"role": "assistant", "content": "<unmask>a</unmask>"},
                                  {"role": "user", "content": "r"},
                                  {"role": "assistant", "content": "b<unmask>c</unmask>"}]})
    assert "".join(map(chr, ex["input_ids"][1:])) == "qarbc"
    assert ex["labels"] == [-100, -100, -100, -100, -100, ord("c")]
    try:
        rt._encode({"messages": conv, "span_markers": "cursed"})
        assert False, "expected ValueError"
    except ValueError:
        pass
    print("span markers: OK")


# ---------------------------------------------------------------------------
# Ingest loop
# ---------------------------------------------------------------------------

def test_attach_generator_invalidates_every_cache_tier():
    # An adapter update must drop the VRAM page table AND the tiers a page can be
    # restored from by hash (CPU page tier, recurrent checkpoints): a page restored
    # from there carries KV computed through the previous adapter.
    rt = make_rt()
    gen = StubGenerator(cpu_tier=True, recurrent=True)
    rt.attach_generator(gen)
    rt.sync_to_inference()
    assert gen.pagetable.resets == 1
    assert gen.pagetable.cpu_tier.clears == 1
    assert gen.recurrent_cache.clears == 1
    # Generators without the optional tiers still work (the common case).
    plain = StubGenerator()
    rt.attach_generator(plain)
    rt.sync_to_inference()
    assert plain.pagetable.resets == 1 and gen.pagetable.resets == 2
    # A disk tier persists across processes and is keyed by model, not adapter:
    # refused loudly rather than served stale.
    try:
        rt.attach_generator(StubGenerator(disk=True))
    except ValueError as e:
        assert "disk cache" in str(e)
    else:
        raise AssertionError("generator with a disk cache tier must be refused")


def test_ingest_batching_and_callbacks():
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=2, grad_accum=2, lr=1e-3), net=net)
    fired = []
    rt.add_update_callback(lambda: fired.append(1))
    gen = StubGenerator(jobs=3)
    rt.attach_generator(gen)

    # 7 samples @ batch 2 -> 4 micro-batches -> 2 accumulation windows.
    samples = [{"text": chr(ord("a") + i)} for i in range(7)]
    stats = rt.ingest(samples)
    assert stats["steps"] == 2 and rt.step == 2
    assert stats["samples"] == 7 and rt.samples_seen == 7
    assert len(net.seen) == 4
    # in-order consumption: first micro-batch holds samples 0..1
    assert net.seen[0][0].shape[0] == 2
    assert net.seen[0][0][0].tolist()[:2] == [1, ord("a")]
    assert net.seen[3][0].shape[0] == 1                     # 7th sample alone
    # one adapter push + one cache nuke + generator drained first
    assert net.applied == 1
    assert gen.pagetable.resets == 1
    assert len(fired) == 1
    assert gen.jobs == 0

    # a second ingest continues the same run
    stats = rt.ingest([{"text": "z"}])
    assert stats["steps"] == 1 and rt.step == 3 and net.applied == 2

    # empty ingest is a no-op (no sync, no callbacks)
    stats = rt.ingest([])
    assert stats["steps"] == 0 and net.applied == 2
    print("ingest batching/callbacks: OK")


def test_ingest_token_weighted_loss():
    # Two micro-batches in one window with 1 and 3 supervised (shifted)
    # tokens and losses 2.0 / 4.0: the token-weighted mean is
    # (2*1 + 4*3) / 4 = 3.5, not the plain mean 3.0.
    net = StubNet(losses=[2.0, 4.0])
    rt = make_rt(RealtimeConfig(batch_size=1, grad_accum=2), net=net)
    stats = rt.ingest([
        {"input_ids": [5, 6], "labels": [5, 6]},              # 1 shifted sup
        {"input_ids": [5, 6, 7, 8], "labels": [5, 6, 7, 8]},  # 3 shifted sup
    ])
    assert stats["steps"] == 1
    assert stats["supervised_tokens"] == 4
    assert abs(stats["mean_loss"] - 3.5) < 1e-6
    print("ingest token-weighted loss: OK")


def test_lr_control():
    rt = make_rt(RealtimeConfig(lr=1e-4))
    assert abs(rt.lr - 1e-4) < 1e-12
    rt.lr = 5e-5
    assert all(abs(g["lr"] - 5e-5) < 1e-12 for g in rt.opt.param_groups)
    rt.ingest([{"text": "a"}], lr=3e-5)
    assert abs(rt.lr - 3e-5) < 1e-12       # per-call override sticks
    print("lr control: OK")


def test_ingest_blocks_inference():
    """While an ingest runs, rt.inference() must wait; after it returns the
    adapter has been applied."""
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=1, grad_accum=1), net=net)
    in_ingest = threading.Event()
    release = threading.Event()
    orig_apply = net.apply_to_native

    def slow_apply(scaling=1.0):
        in_ingest.set()
        release.wait(2)
        orig_apply(scaling)

    net.apply_to_native = slow_apply
    t = threading.Thread(target=rt.ingest, args=([{"text": "a"}],))
    t.start()
    in_ingest.wait(2)
    got_in = {"v": False}

    def reader():
        with rt.inference():
            got_in["v"] = True

    r = threading.Thread(target=reader)
    r.start()
    time.sleep(0.05)
    assert not got_in["v"]                 # blocked while ingest holds write
    release.set()
    t.join(2)
    r.join(2)
    assert got_in["v"] and net.applied == 1
    print("ingest blocks inference: OK")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def test_checkpoint_naming_and_listing():
    now = time.localtime(1700000000)
    name = rt_mod.checkpoint_name(42, now)
    ts = time.strftime("%Y%m%d-%H%M%S", now)
    assert name == f"ckpt-{ts}-step42"
    print("checkpoint naming: OK")


def test_checkpoint_cadence_prune_resume():
    with tempfile.TemporaryDirectory() as d:
        net = StubNet()
        cfg = RealtimeConfig(batch_size=1, grad_accum=1, checkpoint_dir=d,
                             checkpoint_every=2, keep_checkpoints=2, lr=1e-3)
        rt = make_rt(cfg, net=net)
        stats = rt.ingest([{"text": chr(ord("a") + i)} for i in range(6)])
        # 6 steps @ every-2 -> checkpoints at steps 2, 4, 6; pruned to last 2
        assert len(stats["checkpoints"]) == 3
        names = rt_mod.list_realtime_checkpoints(d)
        assert len(names) == 2
        assert names[-1].endswith("-step6")
        last = os.path.join(d, names[-1])
        assert os.path.exists(os.path.join(last, "realtime_trainer_state.pt"))
        with open(os.path.join(last, "realtime_meta.json")) as f:
            meta = json.load(f)
        assert meta["step"] == 6 and meta["config"]["r"] == cfg.r

        # Resume into a fresh coordinator: step counter and optimizer state
        # come back; the adapter is pushed to inference immediately.
        net2 = StubNet()
        rt2 = make_rt(RealtimeConfig(lr=1e-3), net=net2)
        rt2.load(last)
        assert rt2.step == 6 and rt2.samples_seen == 6
        assert net2.loaded == [last]
        assert net2.applied == 1
        # optimizer state actually restored (AdamW step count is per-param)
        st = rt2.opt.state_dict()["state"]
        assert st and all(int(s["step"]) == 6 for s in st.values())
        print("checkpoint cadence/prune/resume: OK")


def test_manual_checkpoint_requires_dir():
    rt = make_rt()
    try:
        rt.checkpoint()
        assert False, "expected ValueError"
    except ValueError:
        pass
    print("manual checkpoint guard: OK")


class OffloadStubNet(StubNet):
    """StubNet that also implements the idle-offload surface, recording the
    interleaving so tests can assert restore-before-train / offload-after-sync
    ordering, and that training never runs while offloaded."""

    def __init__(self, losses=None):
        super().__init__(losses)
        self.offloaded = False
        self.events = []

    def offload_training_state(self):
        assert not self.offloaded
        self.offloaded = True
        self.events.append("offload")
        return True

    def restore_training_state(self):
        self.offloaded = False
        self.events.append("restore")

    def compute_loss(self, *args, **kwargs):
        assert not self.offloaded, "trained while training state was offloaded"
        self.events.append("loss")
        return super().compute_loss(*args, **kwargs)

    def apply_to_native(self, scaling=1.0):
        self.events.append("apply")
        super().apply_to_native(scaling)

    def load_adapter(self, directory):
        assert not self.offloaded, "load_adapter while training state offloaded"
        self.events.append("load")
        return super().load_adapter(directory)


def test_idle_offload_lifecycle():
    net = OffloadStubNet()
    rt = make_rt(net=net)                   # offload_when_idle defaults on
    # Parked immediately at construction (serving footprint from the start).
    assert net.events == ["offload"] and rt._idle_offloaded

    rt.ingest([{"text": "ab"}])
    # Restored before training, trained, pushed to inference, re-parked.
    assert net.events == ["offload", "restore", "loss", "apply", "offload"]
    assert net.offloaded and rt._idle_offloaded

    # load() un-parks around the state surgery and re-parks after the sync.
    with tempfile.TemporaryDirectory() as d:
        cfg_dir = os.path.join(d, "ck")
        net.save_adapter(cfg_dir)
        net.events.clear()
        rt.load(cfg_dir)
        assert net.events == ["restore", "load", "apply", "offload"]
    print("idle offload lifecycle: OK")


def test_idle_offload_disabled():
    net = OffloadStubNet()
    rt = make_rt(RealtimeConfig(offload_when_idle=False), net=net)
    rt.ingest([{"text": "ab"}])
    assert not rt._idle_offloaded
    assert "offload" not in net.events and "restore" not in net.events
    print("idle offload disabled: OK")


def test_idle_offload_plain_stub():
    # A net without the offload surface (the DI contract) must still work:
    # the coordinator only moves optimizer state, which is a CPU no-op here.
    net = StubNet()
    rt = make_rt(net=net)
    assert rt._idle_offloaded
    stats = rt.ingest([{"text": "ab"}])
    assert stats["steps"] == 1 and rt._idle_offloaded
    assert rt._opt_state_homes == []        # nothing was on an accelerator
    print("idle offload without net surface: OK")


class StubAuxModule:
    """One top-level module of a stub component model: the narrow surface
    ModelParker drives (device attribute, unload/load, can_defer_load)."""

    def __init__(self, device, log, name, defer=False):
        self.device = device
        self._log = log
        self._name = name
        self._defer = defer

    def can_defer_load(self):
        return self._defer

    def unload(self):
        self._log.append(f"unload:{self._name}")
        self.device = None

    def load(self, device):
        self._log.append(f"load:{self._name}:{device}")
        self.device = device


class StubSTC:
    def __init__(self, log):
        self._log = log
        self.deferred = 0

    def begin_deferred_load(self):
        self.deferred += 1
        self._log.append("defer+")

    def end_deferred_load(self):
        assert self.deferred > 0
        self.deferred -= 1
        self._log.append("defer-")

    def abort_deferred_load(self):
        assert self.deferred > 0
        self.deferred -= 1
        self._log.append("defer!")

    def close(self):
        self._log.append("stc_close")


class StubAuxModel:
    """Narrow loaded-component-Model surface: .modules, .config.stc,
    loaded_tp. devices[i] is module i's device (None = never loaded)."""

    def __init__(self, devices, log=None, defer_idx=()):
        self.log = log if log is not None else []
        self.loaded_tp = False
        self.config = types.SimpleNamespace(
            stc=StubSTC(self.log),
            infer_params=types.SimpleNamespace(vision_pinned=False),
        )
        self.modules = [
            StubAuxModule(d, self.log, str(i), defer=(i in defer_idx))
            for i, d in enumerate(devices)
        ]


def test_model_parker():
    m = StubAuxModel(["cuda:0", "cpu", None, "cuda:1"], defer_idx={0})
    p = ModelParker(m)
    assert not p.parked

    p.park()
    assert p.parked
    # Only device-resident modules are unloaded; cpu/never-loaded stay put.
    assert m.log == ["unload:0", "unload:3"]
    assert m.modules[1].device == "cpu" and m.modules[2].device is None
    p.park()                                  # idempotent
    assert m.log == ["unload:0", "unload:3"]

    m.log.clear()
    p.unpark()
    assert not p.parked
    # Reloaded to the recorded devices in module order; deferred-load
    # bracketing only where the module supports it; handles closed after.
    assert m.log == ["defer+", "load:0:cuda:0", "defer-",
                     "load:3:cuda:1", "stc_close"]
    assert m.config.stc.deferred == 0
    p.unpark()                                # idempotent
    assert m.log[-1] == "stc_close" and len(m.log) == 5

    # Tensor-parallel models are refused.
    tp = StubAuxModel(["cuda:0"])
    tp.loaded_tp = True
    try:
        ModelParker(tp).park()
        assert False, "expected AssertionError"
    except AssertionError:
        pass
    print("ModelParker park/unpark: OK")


def test_aux_offload_in_ingest():
    events = []
    aux = StubAuxModel(["cuda:0"], log=events)

    class Net(OffloadStubNet):
        def restore_training_state(self):
            # Aux models leave VRAM BEFORE the training state comes back.
            assert aux.modules[0].device is None, \
                "training state restored before aux model was parked"
            super().restore_training_state()

        def compute_loss(self, *args, **kwargs):
            assert aux.modules[0].device is None, \
                "aux model resident in VRAM during training"
            return super().compute_loss(*args, **kwargs)

        def offload_training_state(self):
            # On the way out of an ingest the training state re-parks BEFORE
            # the aux models return. (The construction-time park runs outside
            # any ingest, before aux models are even attached -- skip it.)
            r = super().offload_training_state()
            if "restore" in self.events:
                assert aux.modules[0].device is None, \
                    "aux model returned before training state was re-parked"
            return r

    net = Net()
    rt = make_rt(net=net)
    rt.attach_aux_models(aux, None)           # None entries are ignored
    assert len(rt._aux_parkers) == 1

    rt.ingest([{"text": "ab"}])
    assert aux.modules[0].device == "cuda:0"  # restored for serving
    assert net.events == ["offload", "restore", "loss", "apply", "offload"]
    assert events == ["unload:0", "load:0:cuda:0", "stc_close"]
    print("aux offload in ingest: OK")


class StubCacheLayer:
    """The CacheLayer surface CacheParker drives: device, alloc, free."""

    def __init__(self, device, log, name):
        self.device = device
        self._log = log
        self._name = name

    def free(self):
        self._log.append(f"free:{self._name}")
        self.device = None

    def alloc(self, device):
        self._log.append(f"alloc:{self._name}:{device}")
        self.device = device


class StubCache:
    def __init__(self, kv_devices, rec_devices=(), log=None, tp=False):
        self.log = log if log is not None else []
        self.model = types.SimpleNamespace(loaded_tp=tp)
        self.layers = {i: StubCacheLayer(d, self.log, f"kv{i}")
                       for i, d in enumerate(kv_devices)}
        self.recurrent_layers = {i: StubCacheLayer(d, self.log, f"rec{i}")
                                 for i, d in enumerate(rec_devices)}


def test_cache_parker():
    c = StubCache(["cuda:0", None, "cuda:1"], rec_devices=["cuda:0", "meta"])
    p = CacheParker(c)
    assert not p.parked
    p.park()
    assert p.parked
    # Resident layers are freed; already-freed (None) and meta ones are skipped.
    assert c.log == ["free:kv0", "free:kv2", "free:rec0"]
    p.park()                                  # idempotent
    assert len(c.log) == 3
    c.log.clear()
    p.unpark()
    assert not p.parked
    assert c.log == ["alloc:kv0:cuda:0", "alloc:kv2:cuda:1", "alloc:rec0:cuda:0"]
    assert c.layers[0].device == "cuda:0" and c.layers[1].device is None
    p.unpark()                                # idempotent
    assert len(c.log) == 3
    try:
        CacheParker(StubCache(["cuda:0"], tp=True)).park()
        assert False, "expected AssertionError"
    except AssertionError:
        pass
    print("CacheParker park/unpark: OK")


def test_cache_offload_in_ingest():
    log = []
    cache = StubCache(["cuda:0"], log=log)
    draft = StubCache(["cuda:0"], log=log)
    gen = StubGenerator()
    gen.cache, gen.draft_cache = cache, draft

    class Net(OffloadStubNet):
        def compute_loss(self, *args, **kwargs):
            assert cache.layers[0].device is None and draft.layers[0].device is None, \
                "KV cache resident in VRAM during training"
            return super().compute_loss(*args, **kwargs)

    rt = make_rt(net=Net())
    rt.attach_generator(gen)
    assert len(rt._cache_parkers) == 2
    rt.ingest([{"text": "ab"}])
    assert cache.layers[0].device == "cuda:0" and draft.layers[0].device == "cuda:0"
    assert log == ["free:kv0", "free:kv0", "alloc:kv0:cuda:0", "alloc:kv0:cuda:0"]
    # Page table reset: once by the update callback, once by the unpark.
    assert gen.pagetable.resets == 2

    # Disabled: caches stay allocated, only the callback resets.
    log.clear()
    rt2 = make_rt(config=RealtimeConfig(offload_cache_when_training=False), net=OffloadStubNet())
    gen2 = StubGenerator(); gen2.cache = StubCache(["cuda:0"], log=log)
    rt2.attach_generator(gen2)
    rt2.ingest([{"text": "ab"}])
    assert log == [] and gen2.pagetable.resets == 1

    # Restored on failure too, and the page table still reset.
    class BoomNet(StubNet):
        def compute_loss(self, *a, **k):
            raise RuntimeError("boom")
    log.clear()
    rt3 = make_rt(net=BoomNet())
    gen3 = StubGenerator(); gen3.cache = StubCache(["cuda:0"], log=log)
    rt3.attach_generator(gen3)
    try:
        rt3.ingest([{"text": "ab"}])
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
    assert gen3.cache.layers[0].device == "cuda:0"
    assert log == ["free:kv0", "alloc:kv0:cuda:0"] and gen3.pagetable.resets == 1
    print("cache offload in ingest: OK")


def test_cache_offload_with_aux_parked_draft():
    """A draft cache whose model a ModelParker unloads first is already freed
    when the cache parker runs: skipped on park, and left to the module reload
    on unpark -- no double alloc."""
    log = []
    draft = StubCache(["cuda:0"], log=log)
    aux = StubAuxModel(["cuda:0"], log=log)
    # The aux module's unload/load owns the draft cache layer, as a real
    # module does.
    mod = aux.modules[0]
    _unload, _load = mod.unload, mod.load
    mod.unload = lambda: (_unload(), draft.layers[0].free())
    mod.load = lambda d: (_load(d), draft.layers[0].alloc(d))
    gen = StubGenerator(); gen.cache = StubCache(["cuda:0"], log=log); gen.draft_cache = draft
    rt = make_rt(net=OffloadStubNet())
    rt.attach_generator(gen)
    rt.attach_aux_models(aux)
    rt.ingest([{"text": "ab"}])
    assert log == ["unload:0", "free:kv0", "free:kv0",        # aux (owning draft), then main
                   "alloc:kv0:cuda:0",                          # main cache unparked first
                   "load:0:cuda:0", "alloc:kv0:cuda:0", "stc_close"]  # aux brings draft back
    assert draft.layers[0].device == "cuda:0" and gen.cache.layers[0].device == "cuda:0"
    print("cache offload with aux-parked draft: OK")


def test_aux_offload_restored_on_error():
    aux = StubAuxModel(["cuda:0"])

    class BoomNet(StubNet):
        def compute_loss(self, *args, **kwargs):
            raise RuntimeError("boom")

    rt = make_rt(net=BoomNet())
    rt.attach_aux_models(aux)
    try:
        rt.ingest([{"text": "ab"}])
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
    # Restored despite the failure, and the write lock was released.
    assert aux.modules[0].device == "cuda:0"
    with rt._lock.read(timeout=1.0):
        pass
    print("aux offload restored on ingest failure: OK")


def test_aux_offload_disabled():
    aux = StubAuxModel(["cuda:0"])
    rt = make_rt(RealtimeConfig(offload_aux_when_training=False))
    rt.attach_aux_models(aux)
    rt.ingest([{"text": "ab"}])
    assert aux.log == [] and aux.modules[0].device == "cuda:0"
    print("aux offload disabled: OK")


def test_internal_net_build_passes_head_vocab_chunk():
    """The coordinator's own net build must hand RealtimeConfig.head_vocab_chunk
    to NativeLlamaQLoRA: the single-shot fused head reconstructs the whole
    [hidden, vocab] weight plus two fp32 copies (~12 GB on a 248k-vocab 27B),
    which OOMs a card that is also serving -- seen as CUDA driver errors under
    expandable segments. Chunked by default; 0 opts out."""
    captured = []

    class FakeNative(StubNet):
        def __init__(self, model, **kw):
            super().__init__()
            captured.append(kw)

    fake = types.ModuleType("exl3train.native_llama")
    fake.NativeLlamaQLoRA = FakeNative
    with patch.dict(sys.modules, {"exl3train.native_llama": fake}):
        RealtimeQLoRA(None, StubTokenizer(), RealtimeConfig())
        assert captured[-1]["head_vocab_chunk"] == 32768
        RealtimeQLoRA(None, StubTokenizer(), RealtimeConfig(head_vocab_chunk=0))
        assert captured[-1]["head_vocab_chunk"] == 0
        config = RealtimeConfig.from_dict({"head_vocab_chunk": 8192})
        RealtimeQLoRA(None, StubTokenizer(), config)
        assert captured[-1]["head_vocab_chunk"] == 8192
    print("internal net build passes head_vocab_chunk: OK")


def test_head_only_config_reaches_the_net_build():
    """lora_head / train_mtp / mtp_targets / serving_trunk travel from
    RealtimeConfig into the coordinator's own NativeLlamaQLoRA build; the MTP
    head is handed over only when it trains; and the combinations that cannot
    work are refused before any model is touched."""
    captured = []

    class FakeNative(StubNet):
        def __init__(self, model, **kw):
            super().__init__()
            captured.append(kw)

    fake = types.ModuleType("exl3train.native_llama")
    fake.NativeLlamaQLoRA = FakeNative
    draft = object()
    with patch.dict(sys.modules, {"exl3train.native_llama": fake}):
        RealtimeQLoRA(None, StubTokenizer(), RealtimeConfig())
        kw = captured[-1]
        assert kw["lora_head"] is False and kw["serving_trunk"] is False
        assert kw["mtp_model"] is None and kw["mtp_targets"] is None

        # A draft model passed without train_mtp is NOT trained.
        RealtimeQLoRA(None, StubTokenizer(), RealtimeConfig(), mtp_model=draft)
        assert captured[-1]["mtp_model"] is None

        cfg = RealtimeConfig(target_modules=[], lora_head=True, train_mtp=True,
                             mtp_targets=["fc", "q_proj"], mtp_loss_weight=0.5,
                             serving_trunk=True)
        RealtimeQLoRA(None, StubTokenizer(), cfg, mtp_model=draft)
        kw = captured[-1]
        assert kw["target_modules"] == [] and kw["lora_head"] is True
        assert kw["mtp_model"] is draft and kw["mtp_targets"] == ["fc", "q_proj"]
        assert kw["mtp_loss_weight"] == 0.5 and kw["serving_trunk"] is True

        for bad, match in (
                (RealtimeConfig(train_mtp=True), "mtp_model"),
                (RealtimeConfig(serving_trunk=True, lora_head=True), "head-only"),
                (RealtimeConfig(serving_trunk=True, lora_head=True,
                                target_modules=["q_proj"]), "head-only")):
            try:
                RealtimeQLoRA(None, StubTokenizer(), bad)
            except ValueError as e:
                assert match in str(e), str(e)
            else:
                raise AssertionError(f"expected ValueError matching {match!r}")
    assert RealtimeConfig.from_dict(cfg.to_dict()) == cfg
    print("head-only config reaches the net build: OK")


def test_trained_mtp_head_is_never_parked():
    """attach_aux_models skips the MTP head an ingest trains (it must stay in
    VRAM for the training forwards) but still parks the other components."""
    draft, tower = StubAuxModel(["cpu"]), StubAuxModel(["cpu"])
    rt = make_rt(RealtimeConfig(train_mtp=True, target_modules=[]), mtp_model=draft)
    rt.attach_aux_models(draft, None, tower)
    assert [p.model for p in rt._aux_parkers] == [tower]
    # Without train_mtp the same draft model is an ordinary aux component.
    rt = make_rt(RealtimeConfig(), mtp_model=draft)
    rt.attach_aux_models(draft, tower)
    assert [p.model for p in rt._aux_parkers] == [draft, tower]
    print("trained MTP head is never parked: OK")


def test_head_only_ingest_refuses_preference_samples():
    """The DPO / KTO objectives score through the frozen LM head, so a
    head-training run refuses them up front -- before anything is parked or
    trained -- while SFT samples go through."""
    for cfg in (RealtimeConfig(lora_head=True, target_modules=[]),
                RealtimeConfig(train_mtp=True, target_modules=[])):
        net = StubNet()
        rt = make_rt(cfg, net=net)
        pair = {"prompt_ids": [1, 2, 3], "chosen_ids": [4, 5], "rejected_ids": [6]}
        try:
            rt.ingest([{"text": "abc"}, pair])
        except ValueError as e:
            assert "preference samples (dpo)" in str(e), str(e)
        else:
            raise AssertionError("expected the preference sample to be refused")
        assert net.seen == [] and rt.step == 0
        stats = rt.ingest([{"text": "abc"}, {"text": "defg"}])
        assert stats["sft_samples"] == 2 and len(net.seen) == 2
    print("head-only ingest refuses preference samples: OK")


def test_unload_reload():
    net = StubNet()
    rt = make_rt(net=net)
    fired = []
    rt.add_update_callback(lambda: fired.append(1))
    rt.unload_from_inference()             # never synced -> no-op
    assert net.removed == 0 and not fired
    rt.ingest([{"text": "a"}])
    assert net.applied == 1 and len(fired) == 1
    rt.unload_from_inference()
    assert net.removed == 1 and len(fired) == 2
    rt.sync_to_inference()
    assert net.applied == 2 and len(fired) == 3
    print("unload/reload: OK")


# ---------------------------------------------------------------------------
# Preference samples (DPO / KTO)
# ---------------------------------------------------------------------------

def _render_prompt(sample):
    # a fake template: every prompt message as a segment, then the
    # assistant-turn opener (the generation prompt)
    return [(m["content"], False) for m in sample["prompt"]] + [("<a>", False)]


def _render_conversation(sample):
    # the same fake template for a whole conversation: an assistant turn is
    # the opener, an optional think block, tool calls, the content, the close
    out = []
    for m in sample["messages"]:
        if m["role"] != "assistant":
            out.append((m["content"], False))
            continue
        text = "<a>"
        if m.get("reasoning_content"):
            text += "<t>" + m["reasoning_content"] + "</t>"
        text += m.get("content") or ""
        for call in m.get("tool_calls") or []:
            text += "<c>" + call["function"]["name"] + "</c>"
        out.append((text + "!\n", True))
    return out


def test_encode_preference_structured_completion():
    """reasoning_content / tool_calls in a chosen / rejected / completion
    message are rendered by the template, not dropped."""
    ids = lambda text: [ord(ch) for ch in text]
    rt = make_rt(RealtimeConfig(eot_text="!"), render_prompt=_render_prompt,
                 render_segments=_render_conversation)
    prompt = [{"role": "user", "content": "a"}]

    ex = rt._encode({
        "prompt": prompt,
        "chosen": [{"role": "assistant", "reasoning_content": "r", "content": "c"}],
        "rejected": [{"role": "assistant", "content": "",
                      "tool_calls": [{"function": {"name": "f"}}]}]})
    assert ex["prompt_ids"] == [1] + ids("a<a>")
    # what follows the rendered prompt, closed once by the template's own eot
    assert ex["chosen_ids"] == ids("<t>r</t>c!")
    assert ex["rejected_ids"] == ids("<c>f</c>!")

    # plain-text messages keep the old path byte for byte
    ex = rt._encode({"prompt": prompt,
                     "chosen": [{"role": "assistant", "content": "c"}],
                     "rejected": [{"role": "assistant", "content": "d"}]})
    assert ex["chosen_ids"] == ids("c!") and ex["rejected_ids"] == ids("d!")

    # KTO
    ex = rt._encode({"prompt": prompt, "label": True, "completion": [
        {"role": "assistant", "reasoning_content": "r", "content": "c"}]})
    assert ex["completion_ids"] == ids("<t>r</t>c!")

    structured = [{"role": "assistant", "reasoning_content": "r", "content": "c"}]
    # a rendered-string prompt cannot be re-rendered with the completion
    for bad_rt, sample, needle in (
            (rt, {"prompt": "ab", "chosen": structured, "rejected": "d"},
             "list of messages"),
            (make_rt(render_prompt=_render_prompt),
             {"prompt": prompt, "chosen": structured, "rejected": "d"},
             "render_segments"),
            # the generation prompt disagrees with the rendered conversation
            (make_rt(render_prompt=lambda s: [("a<a><t>", False)],
                     render_segments=lambda s: [("a<a>c!", True)]),
             {"prompt": prompt, "chosen": structured, "rejected": "d"},
             "renders this completion differently")):
        try:
            bad_rt._encode(sample)
            raise AssertionError("expected ValueError")
        except ValueError as e:
            assert needle in str(e), e
    print("encode preference, structured completions: OK")


def test_encode_preference():
    rt = make_rt(RealtimeConfig(eot_text="!"), render_prompt=_render_prompt)

    # DPO, rendered-string prompt: prompt keeps one BOS (auto-prepended,
    # deduped), completions lose theirs and gain the eot; nothing is
    # supervised in the prompt (the kind tag is the only extra key)
    ex = rt._encode({"prompt": "ab", "chosen": "c", "rejected": "de"})
    assert ex["kind"] == "dpo"
    assert ex["prompt_ids"] == [1, ord("a"), ord("b")]
    assert ex["chosen_ids"] == [ord("c"), ord("!")]
    assert ex["rejected_ids"] == [ord("d"), ord("e"), ord("!")]

    # conversational prompt through render_prompt (+ generation prompt);
    # completions as assistant message lists
    ex = rt._encode({"prompt": [{"role": "user", "content": "a"}],
                     "chosen": [{"role": "assistant", "content": "c"}],
                     "rejected": [{"role": "assistant", "content": "d"}]})
    assert ex["prompt_ids"] == [1, ord("a")] + [ord(ch) for ch in "<a>"]
    assert ex["chosen_ids"] == [ord("c"), ord("!")]

    # KTO: label coercion (bool / int / string spellings), kind tag
    ex = rt._encode({"prompt": "ab", "completion": "c", "label": "false"})
    assert ex["kind"] == "kto" and ex["label"] is False
    assert ex["completion_ids"] == [ord("c"), ord("!")]
    assert rt._encode({"prompt": "a", "completion": "c", "label": 1})["label"] is True
    assert rt._encode({"prompt": "a", "completion": "c", "label": True})["label"] is True

    # pre-tokenized forms pass through untouched (no BOS / eot handling)
    ex = rt._encode({"prompt_ids": [5, 6], "chosen_ids": [7],
                     "rejected_ids": [8, 9]})
    assert ex == {"kind": "dpo", "prompt_ids": [5, 6], "chosen_ids": [7],
                  "rejected_ids": [8, 9]}
    ex = rt._encode({"prompt_ids": [5], "completion_ids": [7, 7], "label": 0})
    assert ex == {"kind": "kto", "prompt_ids": [5], "completion_ids": [7, 7],
                  "label": False}

    # malformed rows raise (never silently mistrain)
    for bad in ({"prompt": "a", "completion": "c", "label": "maybe"},
                {"prompt": "a", "chosen": "", "rejected": "d"},
                {"prompt": "a", "completion": "  ", "label": True},
                {"prompt": 7, "chosen": "c", "rejected": "d"}):
        try:
            rt._encode(bad)
            assert False, f"expected ValueError for {bad}"
        except ValueError:
            pass
    try:
        make_rt()._encode({"prompt": [{"role": "user", "content": "a"}],
                           "chosen": "c", "rejected": "d"})
        assert False, "expected ValueError"
    except ValueError as e:
        assert "render_prompt" in str(e)

    # seq_len: completion tail truncated first; prompt-only overflow -> None
    rt = make_rt(RealtimeConfig(seq_len=4, eot_text="!"))
    ex = rt._encode({"prompt": "ab", "chosen": "cd", "rejected": "e"})
    assert ex["chosen_ids"] == [ord("c")] and ex["rejected_ids"] == [ord("e")]
    assert rt._encode({"prompt": "abc", "chosen": "d", "rejected": "e"}) is None
    assert rt._encode({"prompt": "abc", "completion": "d", "label": True}) is None

    # config validation of the loss variants
    for kw in ({"dpo_loss": "bogus"}, {"kto_loss": "bogus"}):
        try:
            RealtimeConfig(**kw)
            assert False, "expected ValueError"
        except ValueError:
            pass
    print("encode preference: OK")


def _pair(prompt, chosen_len, rejected_len):
    return {"prompt_ids": prompt, "chosen_ids": [7] * chosen_len,
            "rejected_ids": [8] * rejected_len}


def test_ingest_dpo():
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=2, grad_accum=1, lr=1e-2,
                                weight_decay=0.0, beta=0.1), net=net)
    fired = []
    rt.add_update_callback(lambda: fired.append(1))
    # 3 pairs @ batch 2 -> micro-batches of 2 and 1 -> 2 steps. Chosen
    # completions are longer (3 tokens vs 1), so the policy's p lifts the
    # chosen logratio more than the rejected one: the gradient pushes p up.
    pairs = [_pair([1, 2], 3, 1), _pair([1, 3], 3, 1), _pair([1, 4], 3, 1)]
    stats = rt.ingest(pairs)

    assert stats["steps"] == 2 and rt.step == 2
    assert stats["samples"] == 3 and rt.samples_seen == 3
    assert stats["skipped"] == 0
    assert stats["sft_samples"] == 0 and stats["mean_loss"] is None
    assert stats["kto"] is None
    assert not net.seen                        # no SFT forward at all
    # first micro-batch: one policy + one reference (adapters off) forward
    # over 2*b rows, chosen block first
    ids0, labels0, attn0, off0 = net.logps_calls[0]
    _, _, _, off1 = net.logps_calls[1]
    assert (off0, off1) == (False, True)
    assert ids0.shape[0] == 4
    assert ids0[0].tolist()[:2] == [1, 2] and ids0[2].tolist()[:2] == [1, 2]
    counts = (labels0[:, 1:] != -100).sum(dim=-1).tolist()
    assert counts == [3, 3, 1, 1]              # chosen ×2, then rejected ×2
    assert labels0[0].tolist()[:2] == [-100, -100]   # prompt masked
    assert len(net.logps_calls) == 4           # 2 micro-batches × (pol, ref)
    assert net.adapters_off is False           # context restored
    # step-0 anchor: policy == reference -> loss ln 2, zero rewards; the
    # second micro-batch ran after one step, so the pair-weighted mean sits
    # at or below ln 2 and p moved up
    d = stats["dpo"]
    assert d["pairs"] == 3
    assert d["loss"] <= math.log(2) + 1e-6
    assert net.p.item() > 0
    assert stats["supervised_tokens"] == 3 * (3 + 1)
    assert stats["total_tokens"] == sum(int(a.sum()) for _, _, a, off
                                        in net.logps_calls if not off)
    assert net.applied == 1 and len(fired) == 1

    # with p > 0 the chosen reward now exceeds the rejected one on every pair
    stats = rt.ingest(pairs)
    d = stats["dpo"]
    assert d["acc"] == 1.0 and d["margin"] > 0
    assert d["loss"] < math.log(2)
    assert rt.step == 4 and net.applied == 2

    # the hinge / ipo variants run through the same path. hinge: relu(1 -
    # beta*delta) still pushes p up; ipo length-normalizes, and the stub's
    # per-token logratio is p on both sides, so its loss is the constant
    # (0 - 1/(2 beta))^2 = 25 at beta 0.1 with a zero gradient.
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=1, grad_accum=3, lr=1e-2,
                                dpo_loss="hinge"), net=net)
    stats = rt.ingest(pairs)
    assert stats["steps"] == 1 and stats["dpo"]["pairs"] == 3
    assert net.p.item() > 0
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=1, grad_accum=3, lr=1e-2,
                                dpo_loss="ipo"), net=net)
    stats = rt.ingest(pairs)
    assert stats["steps"] == 1 and abs(stats["dpo"]["loss"] - 25.0) < 1e-4
    assert net.p.item() == 0.0
    print("ingest dpo: OK")


def test_ingest_orpo():
    """pair_objective='orpo': the same pair samples train reference-free.
    The stub scores every supervised token at -1 + p, so both means are
    equal, the log odds ratio is 0 and the odds term is the constant
    beta*ln2 with zero gradient; the NLL term (1 - p) drives p up."""
    ln2 = math.log(2)
    pairs = [_pair([1, 2], 3, 1), _pair([1, 3], 3, 1), _pair([1, 4], 3, 1)]
    for mode in ("full", "completion"):
        net = StubNet()
        rt = make_rt(RealtimeConfig(batch_size=2, grad_accum=1, lr=1e-2,
                                    weight_decay=0.0, beta=0.1,
                                    pair_objective="orpo", orpo_nll=mode),
                     net=net)
        stats = rt.ingest(pairs)
        assert stats["steps"] == 2 and stats["samples"] == 3
        assert stats["kto"] is None and not net.seen
        # one policy forward per micro-batch, never a reference forward
        assert len(net.logps_calls) == 2
        assert all(not off for _, _, _, off in net.logps_calls)
        ids0, labels0, attn0, _ = net.logps_calls[0]
        assert ids0.shape[0] == 4
        if mode == "full":
            # prompt tokens supervised too (only the pad is masked)
            assert labels0[0].tolist()[:2] == [1, 2]
            assert (labels0 == -100).sum().item() == (attn0 == 0).sum().item()
        else:
            assert labels0[0].tolist()[:2] == [-100, -100]
        d = stats["dpo"]
        assert d["pairs"] == 3
        # first micro-batch at p = 0: loss = NLL 1 + 0.1*ln2; the second ran
        # after a step, so the pair-weighted mean sits strictly below that
        assert d["loss"] < 1 + 0.1 * ln2 and d["loss"] > 0.1 * ln2
        assert net.p.item() > 0
        assert d["margin"] == 0.0           # equal means -> equal rewards
        assert stats["supervised_tokens"] == 3 * (3 + 1)
        assert net.applied == 1
    # config validation
    import pytest
    with pytest.raises(ValueError):
        RealtimeConfig(pair_objective="simpo")
    with pytest.raises(ValueError):
        RealtimeConfig(orpo_nll="prompt")
    print("ingest orpo: OK")


def _row(prompt, comp_len, label):
    return {"prompt_ids": prompt, "completion_ids": [7] * comp_len,
            "label": label}


def test_ingest_kto():
    # batch 2: KL rows from mismatched pairs (prompt i + completion i-1) ->
    # 4 forwards per micro-batch: policy, reference, KL policy, KL reference
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=2, grad_accum=1, lr=1e-2,
                                weight_decay=0.0), net=net)
    rows = [_row([1, 2], 3, True), _row([1, 3], 1, False)]
    stats = rt.ingest(rows)
    assert stats["steps"] == 1 and stats["samples"] == 2
    assert stats["dpo"] is None and stats["mean_loss"] is None
    assert len(net.logps_calls) == 4
    offs = [c[3] for c in net.logps_calls]
    assert offs == [False, True, False, True]
    kl_ids, kl_labels, _, _ = net.logps_calls[2]
    assert kl_ids[0].tolist()[:2] == [1, 2] and kl_ids[1].tolist()[:2] == [1, 3]
    kl_counts = (kl_labels[:, 1:] != -100).sum(dim=-1).tolist()
    assert kl_counts == [1, 3]                 # completions swapped
    # step 0: policy == reference -> KL 0, every row at 1 - sigmoid(0) = 0.5
    k = stats["kto"]
    assert k["samples"] == 2
    assert abs(k["loss"] - 0.5) < 1e-6 and abs(k["kl"]) < 1e-6
    assert abs(k["reward_d"]) < 1e-6 and abs(k["reward_u"]) < 1e-6
    assert stats["supervised_tokens"] == 4
    # the desirable row is longer, so lifting p raises its reward more than
    # the undesirable row's: p moves up
    assert net.p.item() > 0

    # singleton micro-batches: no KL rows (2 forwards each), loss reduces to
    # apo_zero_unpaired; row weights scale the per-row losses
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=1, grad_accum=2, lr=1e-2,
                                desirable_weight=2.0, undesirable_weight=1.0),
                 net=net)
    stats = rt.ingest(rows)
    assert stats["steps"] == 1
    assert len(net.logps_calls) == 4 and [c[3] for c in net.logps_calls] == \
        [False, True, False, True]
    assert all(c[0].shape[0] == 1 for c in net.logps_calls)
    assert abs(stats["kto"]["loss"] - (2.0 * 0.5 + 1.0 * 0.5) / 2) < 1e-6
    assert stats["kto"]["reward_u"] is not None

    # all-desirable batch: reward_u is None, not NaN
    net = StubNet()
    rt = make_rt(RealtimeConfig(batch_size=2, kto_loss="apo_zero_unpaired"),
                 net=net)
    stats = rt.ingest([_row([1, 2], 2, True), _row([1, 3], 2, True)])
    assert stats["kto"]["reward_u"] is None and stats["kto"]["reward_d"] == 0.0
    assert len(net.logps_calls) == 2           # apo_zero: no KL forwards
    print("ingest kto: OK")


def test_ingest_mixed_kinds():
    # A kind change closes the accumulation window: [sft, sft, dpo, sft] at
    # grad_accum 4 is three runs -> three steps, in order, and the SFT
    # mean loss only counts the SFT rows.
    net = StubNet(losses=[2.0, 2.0, 6.0])
    rt = make_rt(RealtimeConfig(batch_size=1, grad_accum=4), net=net)
    stats = rt.ingest([
        {"input_ids": [5, 6], "labels": [5, 6]},
        {"input_ids": [5, 6], "labels": [5, 6]},
        _pair([1, 2], 2, 1),
        {"input_ids": [5, 6], "labels": [5, 6]},
    ])
    assert stats["steps"] == 3 and rt.step == 3
    assert stats["samples"] == 4 and rt.samples_seen == 4
    assert stats["sft_samples"] == 3 and stats["dpo"]["pairs"] == 1
    assert abs(stats["mean_loss"] - (2.0 + 2.0 + 6.0) / 3) < 1e-6
    assert len(net.seen) == 3 and len(net.logps_calls) == 2
    assert stats["supervised_tokens"] == 3 * 1 + (2 + 1)
    assert net.applied == 1

    # skipped rows (prompt fills seq_len) are counted, the rest still train;
    # an ingest of only skipped rows is a no-op that reports the count
    rt = make_rt(RealtimeConfig(seq_len=3), net=StubNet())
    stats = rt.ingest([_pair([1, 2, 3], 1, 1), {"text": "ab"}])
    assert stats["skipped"] == 1 and stats["steps"] == 1
    stats = rt.ingest([_pair([1, 2, 3], 1, 1)])
    assert stats["skipped"] == 1 and stats["steps"] == 0
    assert stats["dpo"] is None and stats["kto"] is None
    print("ingest mixed kinds: OK")


# ---------------------------------------------------------------------------
# Image+text samples (the `vision` service)
# ---------------------------------------------------------------------------

import re as _re

_IMG_RE = _re.compile(r"(<\$IMG\d+\$>)")


class StubVision:
    """The narrow vision-service surface RealtimeQLoRA drives (VisionData's
    contract): an image part becomes a 4-token layout [START, slot, slot,
    END] with 2 frozen feature rows (fp32 constants k+1), on a 1x4x2 patch
    grid with merge 2 (== 2 tokens, so mRoPE positions are exercised)."""
    START, END, PH = 90, 91, 92

    def __init__(self, mrope=False, on_encode=None):
        self.mrope = mrope
        self.on_encode = on_encode
        self.flattened = 0

    def flatten(self, messages, base_dir=None):
        out, refs = [], []
        for m in messages:
            c = m.get("content")
            if not isinstance(c, list):
                out.append(m)
                continue
            pieces = []
            for p in c:
                if (p.get("type") or "text") == "text":
                    pieces.append(p["text"])
                else:
                    pieces.append(f"<$IMG{len(refs)}$>")
                    path = p["path"]
                    refs.append(types.SimpleNamespace(
                        key=("path", path, base_dir), load=lambda: None))
            out.append({**m, "content": "".join(pieces)})
        self.flattened += 1
        return out, refs

    def encode_segments(self, segments, refs):
        if self.on_encode is not None:
            self.on_encode()
        feats = {k: vis_mod.ImageFeatures(
            token_ids=[self.START, vis_mod.IMAGE_SLOT, vis_mod.IMAGE_SLOT, self.END],
            n_tokens=2, grid_thw=(1, 4, 2), merge_size=2,
            embeds=torch.full((2, 4), float(k + 1)), deepstack=None)
            for k in range(len(refs))}
        ids, labels, images = [], [], []
        for text, sup in segments:
            for piece in _IMG_RE.split(text):
                if not piece:
                    continue
                m = _re.fullmatch(r"<\$IMG(\d+)\$>", piece)
                if m:
                    k = int(m.group(1))
                    images.append((len(ids), k))
                    lay = [self.PH if t == vis_mod.IMAGE_SLOT else t
                           for t in feats[k].token_ids]
                    ids += lay
                    labels += [-100] * len(lay)
                else:
                    t = [ord(ch) for ch in piece]
                    ids += t
                    labels += t if sup else [-100] * len(t)
        return ids, labels, images, feats


def _img_user(text, *paths):
    return {"role": "user", "content":
            [{"type": "image", "path": p} for p in paths]
            + [{"type": "text", "text": text}]}


def _render_pair(sample):
    m = sample["messages"]
    return [(m[0]["content"], False), (m[1]["content"], True)]


def test_vision_encode_sft():
    S = StubVision
    rt = make_rt(render_segments=_render_pair, vision=StubVision())
    ex = rt._encode({"messages": [_img_user("q", "a.png"),
                                  {"role": "assistant", "content": "r"}]})
    # BOS prepended (add_bos; shifts the image start), layout spliced where
    # the image part sat, image tokens + prompt masked, reply supervised.
    assert ex["input_ids"] == [1, S.START, S.PH, S.PH, S.END, ord("q"), ord("r")]
    assert ex["labels"] == [-100, -100, -100, -100, -100, -100, ord("r")]
    (start, f), = ex["images"]
    assert start == 1 and f.slot_offsets == [1, 2] and f.n_tokens == 2

    # The splice reaches the forward: index points the two slot positions at
    # the feature rows, text positions are -1; no positions on a non-mRoPE
    # tower; a text-only sample carries no mm at all.
    net = rt.net
    rt.ingest([{"messages": [_img_user("q", "a.png"),
                             {"role": "assistant", "content": "r"}]},
               {"text": "zz"}])
    (mm, pos), (mm2, pos2) = net.mm_seen
    assert pos is None and mm2 is None and pos2 is None
    assert mm["index"].tolist() == [[-1, -1, 0, 1, -1, -1, -1]]
    assert mm["embeds"].shape == (2, 4) and float(mm["embeds"][0, 0]) == 1.0
    assert mm["deepstack"] is None
    assert mm["spans"].tolist() == [[-1, -1, 0, 0, -1, -1, -1]]
    print("vision encode sft + splice: OK")


def test_vision_mrope_batch():
    """An image row next to a (shorter) text row in one micro-batch on an
    mRoPE tower: [3, b, t] positions -- the image row's from the kernel
    mirror at ITS length, the text row sequential -- zero-padded to the
    batch; the mm index is -1 on the text row."""
    rt = make_rt(RealtimeConfig(batch_size=2), render_segments=_render_pair,
                 vision=StubVision(mrope=True))
    rt.ingest([{"messages": [_img_user("q", "a.png"),
                             {"role": "assistant", "content": "r"}]},
               {"text": "xy"}])
    (mm, pos), = rt.net.mm_seen
    assert pos.shape == (3, 2, 7)
    ref = vis_mod.mrope_position_ids(7, [(2, 2, (1, 4, 2))], 2)
    assert pos[:, 0].tolist() == ref.tolist()
    assert pos[:, 1].tolist() == [[0, 1, 2, 0, 0, 0, 0]] * 3
    assert mm["index"].tolist() == [[-1, -1, 0, 1, -1, -1, -1], [-1] * 7]
    stats = rt.ingest([{"messages": [_img_user("q", "a.png", "b.png"),
                                     {"role": "assistant", "content": "r"}]}])
    assert stats["image_samples"] == 1 and stats["image_tokens"] == 4
    print("vision mrope batch: OK")


def test_vision_preference():
    rt = make_rt(render_segments=_render_pair, render_prompt=_render_prompt,
                 vision=StubVision(mrope=True))
    S = StubVision
    # DPO: the image lives in the prompt; both the chosen and the rejected
    # row carry it, positions run over prompt + completion per row.
    ex = rt._encode({"prompt": [_img_user("q", "a.png")],
                     "chosen": "yes", "rejected": "n"})
    assert ex["kind"] == "dpo"
    # layout, the question, then the fake template's assistant opener "<a>"
    assert ex["prompt_ids"] == ([1, S.START, S.PH, S.PH, S.END, ord("q")]
                                + [ord(ch) for ch in "<a>"])
    assert [s for s, _ in ex["images"]] == [1]
    rt.ingest([{"prompt": [_img_user("q", "a.png")],
                "chosen": "yes", "rejected": "n"}])
    (mm, pos), (mm_ref, pos_ref) = rt.net.mm_logps     # policy, reference
    assert mm is mm_ref and pos is pos_ref
    assert mm["index"].shape == (2, 12) and pos.shape == (3, 2, 12)
    assert mm["index"][:, 2:4].tolist() == [[0, 1], [2, 3]]
    assert mm["embeds"].shape == (4, 4)
    lens = [9 + 3, 9 + 1]
    for b, n in enumerate(lens):
        ref = vis_mod.mrope_position_ids(n, [(2, 2, (1, 4, 2))], 2)
        assert pos[:, b, :n].tolist() == ref.tolist()
        assert pos[:, b, n:].abs().sum() == 0

    # KTO rows (batch 2 -> KL rows too) carry the prompt's image on every
    # assembled row, the mismatched KL rows included.
    rt = make_rt(RealtimeConfig(batch_size=2), render_prompt=_render_prompt,
                 vision=StubVision())
    rt.ingest([{"prompt": [_img_user("q", "a.png")], "completion": "ok",
                "label": True},
               {"prompt": [_img_user("q", "b.png")], "completion": "no",
                "label": False}])
    assert len(rt.net.mm_logps) == 4            # pol, ref, pol_kl, ref_kl
    for mm, pos in rt.net.mm_logps:
        assert pos is None and mm["index"].shape[0] == 2
        assert (mm["index"] >= 0).sum(dim=1).tolist() == [2, 2]
    # A string prompt stays a text row (no images key at all).
    ex = rt._encode({"prompt": "p", "completion": "c", "label": True})
    assert "images" not in ex
    print("vision preference rows: OK")


def test_vision_skip_and_refuse():
    # An image layout that would be cut by seq_len skips the sample (the
    # text after it may be truncated, the image never is).
    rt = make_rt(RealtimeConfig(seq_len=4), render_segments=_render_pair,
                 vision=StubVision())
    sample = {"messages": [_img_user("q", "a.png"),
                           {"role": "assistant", "content": "r"}]}
    assert rt._encode(sample) is None
    stats = rt.ingest([sample])
    assert stats["steps"] == 0 and stats["skipped"] == 1
    rt = make_rt(RealtimeConfig(seq_len=6), render_segments=_render_pair,
                 vision=StubVision())
    ex = rt._encode(sample)
    assert len(ex["input_ids"]) == 6 and ex["labels"][-1] == -100

    # Without a vision service an image sample is refused loudly; text
    # samples on the same coordinator still train.
    rt = make_rt(render_segments=_render_pair, render_prompt=_render_prompt)
    for s in (sample, {"prompt": [_img_user("q", "a.png")], "chosen": "a",
                       "rejected": "b"}):
        try:
            rt.ingest([s])
            assert False, "expected ValueError"
        except ValueError as e:
            assert "vision" in str(e)
    with rt._lock.read(timeout=1.0):             # lock released after the raise
        pass
    assert rt.ingest([{"messages": [{"role": "user", "content": "q"},
                                    {"role": "assistant", "content": "r"}]}
                      ])["steps"] == 1
    # The base dir reaches the service (relative image paths in a file).
    vis = StubVision()
    rt = make_rt(render_segments=_render_pair, vision=vis)
    seen = {}
    vis.on_encode = lambda: None
    orig = vis.flatten

    def flatten(messages, base_dir=None):
        seen["base"] = base_dir
        return orig(messages, base_dir)
    vis.flatten = flatten
    rt.ingest([sample], image_base_dir="/data/imgs")
    assert seen["base"] == "/data/imgs"
    print("vision skip / refuse / base dir: OK")


def test_vision_encode_before_park():
    """Image features are produced while the (attached) vision tower is
    still resident -- encoding runs under the write lock BEFORE the aux park
    -- and the training forwards then run with it parked."""
    aux = StubAuxModel(["cuda:0"])

    def on_encode():
        assert aux.modules[0].device == "cuda:0", \
            "vision tower parked before the image sample was encoded"

    class Net(StubNet):
        def compute_loss(self, *a, **kw):
            assert aux.modules[0].device is None, "tower resident during training"
            return super().compute_loss(*a, **kw)

    rt = make_rt(net=Net(), render_segments=_render_pair,
                 vision=StubVision(on_encode=on_encode))
    rt.attach_aux_models(aux)
    stats = rt.ingest([{"messages": [_img_user("q", "a.png"),
                                     {"role": "assistant", "content": "r"}]}])
    assert stats["steps"] == 1 and stats["image_samples"] == 1
    assert aux.modules[0].device == "cuda:0"
    print("vision encode before aux park: OK")


def test_ingest_skips_nonfinite_loss_and_grad():
    """R2-04: RealtimeQLoRA must skip optimizer step on nonfinite loss or grad
    without poisoning weights, Adam moments, step count, or samples_seen."""
    class BadNet(StubNet):
        def __init__(self):
            super().__init__()
            self.mode = "ok"
        def compute_loss(self, input_ids, labels, **kw):
            loss = super().compute_loss(input_ids, labels, **kw)
            if self.mode == "nan_loss":
                return loss * float("nan")
            if self.mode == "nan_grad":
                def _poison(g):
                    return torch.full_like(g, float("nan"))
                # Attach hook to the trainable parameter's contribution
                p = self.trainable_parameters()[0]
                return loss + (p.sum() * 0.0) + p.register_hook(_poison) * 0 if False else loss
            return loss

    net = BadNet()
    rt = make_rt(net=net)
    # 1. Healthy step establishes Adam moments and baseline weights.
    s0 = rt.ingest([{"text": "hello world"}])
    assert s0["steps"] == 1 and rt.step == 1 and rt.samples_seen == 1
    w_before = [p.detach().clone() for p in net.trainable_parameters()]

    # 2. NaN loss must be skipped without stepping or advancing counters.
    net.mode = "nan_loss"
    s1 = rt.ingest([{"text": "bad loss sample"}])
    assert s1["steps"] == 0 and s1["skipped"] == 1
    assert rt.step == 1 and rt.samples_seen == 1
    for wb, p in zip(w_before, net.trainable_parameters()):
        assert torch.equal(wb, p), "weights changed on NaN loss"
        assert torch.isfinite(p).all()

    # 3. Finite loss with NaN gradient must also be skipped without poisoning Adam.
    net.mode = "ok"
    p0 = net.trainable_parameters()[0]
    hook = p0.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        s2 = rt.ingest([{"text": "bad grad sample"}])
    finally:
        hook.remove()
    assert s2["steps"] == 0 and s2["skipped"] == 1
    assert rt.step == 1 and rt.samples_seen == 1
    for wb, p in zip(w_before, net.trainable_parameters()):
        assert torch.equal(wb, p), "weights changed on NaN grad"

    # 4. Subsequent healthy ingest still trains cleanly with unpoisoned moments.
    s3 = rt.ingest([{"text": "good recovery sample"}])
    assert s3["steps"] == 1 and rt.step == 2 and rt.samples_seen == 2
    for p in net.trainable_parameters():
        assert torch.isfinite(p).all()
    print("nonfinite loss & grad guard: OK")


def test_phase5_concurrency_recovery_and_pruning(tmp_path):
    """R2-33..36, R3-16,32,49..51: lock-timeout lr isolation, serialized
    checkpoint/load, empty-target SFT skip, weights-only load reset, partial
    park & mid-ingest failure recovery, and numeric step9->step10 pruning."""
    import pytest

    # 1. Lock-timeout lr isolation + serialized checkpoint/load (R2-33/R3-50)
    rt = make_rt(RealtimeConfig(lr=1e-4, checkpoint_dir=str(tmp_path / "ck0")))
    with rt.inference():
        with pytest.raises(TimeoutError):
            rt.ingest([{"text": "hi"}], lr=9e-5, lock_timeout=0.01)
        assert rt.lr == 1e-4, "timed-out ingest mutated rt.lr!"
        with pytest.raises(TimeoutError):
            rt.checkpoint(lock_timeout=0.01)
        with pytest.raises(TimeoutError):
            rt.load(str(tmp_path / "ck0"), lock_timeout=0.01)

    # 2. Empty-target SFT rows skipped before touching optimizer/counters (R3-16)
    st_empty = rt.ingest([
        {"input_ids": [1, 2, 3], "labels": [-100, -100, -100]},
        {"input_ids": [1], "labels": [1]},
    ])
    assert st_empty["steps"] == 0 and st_empty["skipped"] == 2
    assert rt.step == 0 and rt.samples_seen == 0 and not rt.opt.state

    # 3. Weights-only load() resets optimizer moments, step, and samples_seen (R2-34/R3-51)
    rt.ingest([{"text": "ab"}, {"text": "cd"}])
    assert rt.step == 1 and rt.samples_seen == 2 and len(rt.opt.state) > 0
    weights_only_dir = tmp_path / "weights_only"
    rt.net.save_adapter(str(weights_only_dir))
    rt.load(str(weights_only_dir))
    assert rt.step == 0 and rt.samples_seen == 0 and len(rt.opt.state) == 0

    # 4a. Partial ModelParker.park() failure still restores already-unloaded modules (R2-35/R3-49)
    aux_part = StubAuxModel(["cuda:0", "cuda:0"])
    orig_unload_1 = aux_part.modules[1].unload
    def _boom_unload():
        raise RuntimeError("unload failed on mod 1")
    aux_part.modules[1].unload = _boom_unload
    rt_p = make_rt(net=OffloadStubNet())
    rt_p.attach_aux_models(aux_part)
    with pytest.raises(RuntimeError, match="unload failed"):
        rt_p.ingest([{"text": "ab"}])
    assert aux_part.modules[0].device == "cuda:0", "module 0 stranded after partial park failure!"
    assert aux_part.modules[1].device == "cuda:0"
    aux_part.modules[1].unload = orig_unload_1

    # 4b. Mid-ingest failure after step 1 clears grads, syncs step 1, re-offloads, unparks (R2-36)
    class FailOnSecondStepNet(OffloadStubNet):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def compute_loss(self, input_ids, labels, **kw):
            self.calls += 1
            if self.calls == 2:
                # Leave a gradient on self.p before raising to verify finally clears it
                (self.p.sum() * 1.0).backward()
                raise RuntimeError("step 2 oom")
            return super().compute_loss(input_ids, labels, **kw)

    fnet = FailOnSecondStepNet()
    aux2 = StubAuxModel(["cuda:0"])
    gen2 = StubGenerator(); gen2.cache = StubCache(["cuda:0"])
    rt_f = make_rt(RealtimeConfig(batch_size=1, grad_accum=1), net=fnet)
    rt_f.attach_aux_models(aux2)
    rt_f.attach_generator(gen2)
    with pytest.raises(RuntimeError, match="step 2 oom"):
        rt_f.ingest([{"text": "aa"}, {"text": "bb"}])
    assert rt_f.step == 1
    assert fnet.p.grad is None, "partial grad not cleared on mid-ingest failure"
    assert fnet.applied == 1, "committed step 1 not synced to inference on failure"
    assert rt_f._idle_offloaded and fnet.offloaded
    assert aux2.modules[0].device == "cuda:0"
    assert gen2.cache.layers[0].device == "cuda:0"

    # 5. Same-second step9 -> step10 numeric sort & foreign ckpt-* untouched (R3-32)
    ck_root = tmp_path / "pruning"
    ck_root.mkdir()
    foreign = ck_root / "ckpt-manual-backup"
    foreign.mkdir()
    frozen_now = time.localtime(1700000000)
    rt_ck = make_rt(RealtimeConfig(checkpoint_dir=str(ck_root), keep_checkpoints=1))
    with patch.object(rt_mod.time, "localtime", return_value=frozen_now):
        rt_ck.step = 9
        p9 = rt_ck.checkpoint()
        rt_ck.step = 10
        p10 = rt_ck.checkpoint()
    assert not os.path.exists(p9), "older step9 was not pruned"
    assert os.path.exists(p10), "newer step10 was wrongly pruned by lexical sort!"
    assert foreign.is_dir(), "unrelated ckpt-manual-backup directory was deleted!"
    assert rt_mod.list_realtime_checkpoints(str(ck_root)) == [os.path.basename(p10)]
    print("phase 5 concurrency, recovery & pruning: OK")


if __name__ == "__main__":
    test_rwlock()
    test_encode_prompt_response()
    test_encode_text_and_pretokenized()
    test_encode_truncation()
    test_encode_messages()
    test_last_turn_only()
    test_span_markers()
    test_ingest_batching_and_callbacks()
    test_ingest_token_weighted_loss()
    test_encode_preference()
    test_encode_preference_structured_completion()
    test_ingest_dpo()
    test_ingest_kto()
    test_ingest_mixed_kinds()
    test_lr_control()
    test_ingest_blocks_inference()
    test_checkpoint_naming_and_listing()
    test_checkpoint_cadence_prune_resume()
    test_manual_checkpoint_requires_dir()
    test_idle_offload_lifecycle()
    test_idle_offload_disabled()
    test_idle_offload_plain_stub()
    test_model_parker()
    test_aux_offload_in_ingest()
    test_aux_offload_restored_on_error()
    test_aux_offload_disabled()
    test_cache_parker()
    test_cache_offload_in_ingest()
    test_cache_offload_with_aux_parked_draft()
    test_internal_net_build_passes_head_vocab_chunk()
    test_head_only_config_reaches_the_net_build()
    test_trained_mtp_head_is_never_parked()
    test_head_only_ingest_refuses_preference_samples()
    test_unload_reload()
    test_vision_encode_sft()
    test_vision_mrope_batch()
    test_vision_preference()
    test_vision_skip_and_refuse()
    test_vision_encode_before_park()
    test_ingest_skips_nonfinite_loss_and_grad()
    print("\nALL OK")
