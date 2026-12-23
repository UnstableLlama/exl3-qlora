"""
CPU unit tests for the continual-MTP stack:
  * Streaming top-K KL distillation (``fused_linear_topk_kl`` and
    ``fused_linear_topk_kl_vocab_chunked``): parity + fp64 gradcheck against
    dense KL, softcap, temperature != 1, padded in_features, and K=1/T=1
    equivalence to hard cross-entropy.
  * ``trunk_hidden`` fast path + top-K KL in ``NativeLlamaQLoRA`` (MTP head
    trains identically without ever invoking the trunk; kl_alpha blending;
    lora_head materialized KL; refusal when trunk trains).
  * Head-only KV cache preservation + ``ingest()`` failure-recovery cleanup
    ordering in ``RealtimeQLoRA`` (grads freed & training state offloaded
    BEFORE caches and aux models unpark).
  * ``bake_mtp()`` / ``rollback_mtp()`` / ``load_baked_mtp()``: drift-free
    fp32 host-RAM masters across repeated bakes, atomic safetensors overlay
    writes, stale sibling subkey stripping on reload, DiffLinear frozen-base
    refresh, zero runtime LoRA overhead after bake, optimizer state reset,
    transactional safety on quantization failure, and rollback to previous
    bake or original base.
  * ``ContinualMTP`` drop-in controller: 50k-token ``tail_window_crop``,
    byte-bounded ring buffer eviction, rejection-weighted replay sampling,
    acceptance watchdog + automatic rollback in ``step_idle()``, and
    ``_GeneratorMTPObserver`` step-by-step alignment (prefill, speculative
    multi-token decode, top-K capture, requeue, abort, EOS).

No GPU, no compiled extension, no real model needed.
Run:  python tests/test_continual_mtp.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_native_llama as tnl       # noqa: E402
import test_serving_trunk as tst      # noqa: E402
import test_realtime as trt           # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TRAIN_DIR = os.path.join(_ROOT, "exllamav3", "training")

# Load the new modules into the same synthetic "exl3train" package used by
# test_native_llama and test_realtime so relative imports resolve identically.
import importlib.util


def _load_into(pkg_name: str, mod_name: str):
    full = f"{pkg_name}.{mod_name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(
        full, os.path.join(_TRAIN_DIR, f"{mod_name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[full] = m
    spec.loader.exec_module(m)
    return m


_nl = tnl._nl
_fc = sys.modules["exl3train.fused_ce"]
_bake_nl = _load_into("exl3train", "mtp_bake")
_cmtp_rt = _load_into("exl3train", "mtp_continual")

fused_linear_cross_entropy = _fc.fused_linear_cross_entropy
fused_linear_topk_kl = _fc.fused_linear_topk_kl
fused_linear_topk_kl_vocab_chunked = _fc.fused_linear_topk_kl_vocab_chunked

MTPBakeState = _bake_nl.MTPBakeState
bake_mtp = _bake_nl.bake_mtp
rollback_mtp = _bake_nl.rollback_mtp
load_baked_mtp = _bake_nl.load_baked_mtp

ContinualMTP = _cmtp_rt.ContinualMTP
ContinualMTPConfig = _cmtp_rt.ContinualMTPConfig
ContinualMTPBuffer = _cmtp_rt.ContinualMTPBuffer
MTPAcceptanceWatchdog = _cmtp_rt.MTPAcceptanceWatchdog
tail_window_crop = _cmtp_rt.tail_window_crop


def _dense_topk_kl(hidden, weight, labels, topk_ids, topk_logprobs,
                   softcap=0.0, temperature=1.0, ignore_index=-100):
    h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    if h.shape[-1] < weight.shape[0]:
        h = F.pad(h, (0, weight.shape[0] - h.shape[-1]))
    lbl = labels[:, 1:].reshape(-1)
    valid = lbl != ignore_index
    logits = h @ weight
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    zt = logits / temperature
    lse = torch.logsumexp(zt, dim=-1)
    t_ids = topk_ids[:, 1:, :].reshape(-1, topk_ids.shape[-1])
    t_lp = topk_logprobs[:, 1:, :].reshape(-1, topk_logprobs.shape[-1])
    log_q = F.log_softmax(t_lp / temperature, dim=-1)
    q = torch.exp(log_q)
    tgt_zt = zt.gather(-1, t_ids)
    kl = (temperature ** 2) * ((q * log_q).sum(-1) + lse - (q * tgt_zt).sum(-1))
    kl = torch.where(valid, kl, torch.zeros_like(kl))
    return kl.sum() / max(int(valid.sum().item()), 1)


# ---------------------------------------------------------------------------
# 1. Streaming Top-K KL (single-shot + vocab-chunked) parity & gradcheck
# ---------------------------------------------------------------------------

def test_topk_kl_parity_and_gradcheck():
    torch.manual_seed(42)
    b, t, d, v, k = 2, 7, 12, 32, 5
    h = torch.randn(b, t, d, dtype=torch.float64, requires_grad=True)
    w = torch.randn(d, v, dtype=torch.float64) * 0.3
    labels = torch.randint(0, v, (b, t))
    labels[:, :2] = -100
    labels[1, -2:] = -100
    topk_ids = torch.stack([torch.randperm(v)[:k] for _ in range(b * t)]).view(b, t, k)
    topk_lp = torch.randn(b, t, k, dtype=torch.float64)

    for cap, temp in ((0.0, 1.0), (15.0, 1.0), (0.0, 2.0), (10.0, 1.5)):
        h_ref = h.detach().clone().requires_grad_(True)
        l_ref = _dense_topk_kl(h_ref, w, labels, topk_ids, topk_lp,
                               softcap=cap, temperature=temp)
        l_ref.backward()

        h_ss = h.detach().clone().requires_grad_(True)
        l_ss = fused_linear_topk_kl(
            h_ss, lambda: w, labels, topk_ids, topk_lp,
            chunk=3, softcap=cap, temperature=temp)
        l_ss.backward()

        h_vc = h.detach().clone().requires_grad_(True)
        l_vc = fused_linear_topk_kl_vocab_chunked(
            h_vc, lambda a, n: w[:, a:a + n], labels, topk_ids, topk_lp,
            vocab_size=v, vocab_chunk=12, token_chunk=3, granularity=4,
            softcap=cap, temperature=temp)
        l_vc.backward()

        assert abs(l_ref.item() - l_ss.item()) < 1e-10, (cap, temp, l_ref.item(), l_ss.item())
        assert abs(l_ref.item() - l_vc.item()) < 1e-10, (cap, temp, l_ref.item(), l_vc.item())
        assert (h_ref.grad - h_ss.grad).abs().max().item() < 1e-10
        assert (h_ref.grad - h_vc.grad).abs().max().item() < 1e-10

    # Autograd gradcheck on both single-shot and vocab-chunked paths.
    h_gc = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    w_gc = torch.randn(6, 16, dtype=torch.float64) * 0.2
    lbl_gc = torch.tensor([[-100, 3, 5, 7], [-100, 1, -100, 9]])
    ids_gc = torch.randint(0, 16, (2, 4, 4))
    lp_gc = torch.randn(2, 4, 4, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: fused_linear_topk_kl(
            x, lambda: w_gc, lbl_gc, ids_gc, lp_gc, chunk=2, softcap=8.0, temperature=1.5),
        (h_gc,), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradcheck(
        lambda x: fused_linear_topk_kl_vocab_chunked(
            x, lambda a, n: w_gc[:, a:a + n], lbl_gc, ids_gc, lp_gc,
            vocab_size=16, vocab_chunk=8, token_chunk=2, granularity=4,
            softcap=8.0, temperature=1.5),
        (h_gc,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # K=1, T=1 reduces exactly to hard cross-entropy.
    h_ce = h.detach().clone().requires_grad_(True)
    l_ce = fused_linear_cross_entropy(h_ce, lambda: w, labels, chunk=3)
    l_ce.backward()
    h_k1 = h.detach().clone().requires_grad_(True)
    l_k1 = fused_linear_topk_kl(
        h_k1, lambda: w, labels, labels.clamp_min(0).unsqueeze(-1),
        torch.zeros(b, t, 1, dtype=torch.float64), chunk=3)
    l_k1.backward()
    assert abs(l_ce.item() - l_k1.item()) < 1e-10
    assert (h_ce.grad - h_k1.grad).abs().max().item() < 1e-10

    # Padded in_features (w.shape[0] > d).
    w_pad = torch.cat([w, torch.zeros(4, v, dtype=torch.float64)], dim=0)
    h_p = h.detach().clone().requires_grad_(True)
    l_p = fused_linear_topk_kl_vocab_chunked(
        h_p, lambda a, n: w_pad[:, a:a + n], labels, topk_ids, topk_lp,
        vocab_size=v, vocab_chunk=16, token_chunk=3, granularity=4)
    l_p.backward()
    l_base = _dense_topk_kl(h.detach(), w, labels, topk_ids, topk_lp)
    assert abs(l_p.item() - l_base.item()) < 1e-10
    print("[continual-mtp] top-K KL parity, gradcheck, K=1==CE, padded in_features PASSED")


# ---------------------------------------------------------------------------
# 2. trunk_hidden fast path + top-K KL inside NativeLlamaQLoRA
# ---------------------------------------------------------------------------

def test_trunk_hidden_fast_path_and_topk_in_native():
    w = tst._world(seed=29)
    native = tst._net(w, serving=False, lora_head=False)
    fast = tst._net(w, serving=True, half=False, lora_head=False)
    wn = tst._attach_mtp(native, w, seed=31)
    wf = tst._attach_mtp(fast, w, seed=31)

    torch.manual_seed(7)
    ids, labels, attn = tst._batch(w, pad_rows=((1, 2),))
    with torch.no_grad():
        trunk_h = native.forward(ids, attn)            # [b, t, d]

    # Poison fast.model so any call to the trunk would fail loudly.
    def _boom(*a, **kw):
        raise AssertionError("trunk should NOT run when trunk_hidden is supplied")
    fast.model.forward = _boom

    # Exact parity on CE loss & MTP gradients while skipping the trunk!
    native.zero_grad(set_to_none=True)
    fast.zero_grad(set_to_none=True)
    ln = native.compute_loss(ids, labels, attention_mask=attn)
    lf = fast.compute_loss(ids, labels, attention_mask=attn, trunk_hidden=trunk_h)
    ln.backward()
    lf.backward()
    assert abs(ln.item() - lf.item()) < 1e-5, (ln.item(), lf.item())
    for a, b in zip(wn, wf):
        assert (a.lora_b.grad - b.lora_b.grad).abs().max().item() < 1e-5

    # Top-K KL + kl_alpha blend (both frozen fused head and lora_head).
    topk_ids = torch.randint(0, w.V, (*ids.shape, 4))
    topk_lp = torch.randn(*ids.shape, 4)
    fast.zero_grad(set_to_none=True)
    l_kl = fast.compute_loss(
        ids, labels, attention_mask=attn, trunk_hidden=trunk_h,
        topk_ids=topk_ids, topk_logprobs=topk_lp, kl_alpha=1.0, kl_temperature=1.5)
    l_kl.backward()
    assert wf[0].lora_b.grad is not None and wf[0].lora_b.grad.abs().sum() > 0

    l_blend = fast.compute_loss(
        ids, labels, attention_mask=attn, trunk_hidden=trunk_h,
        topk_ids=topk_ids, topk_logprobs=topk_lp, kl_alpha=0.5, kl_temperature=1.5)
    expected_blend = 0.5 * lf.item() + 0.5 * l_kl.item()
    assert abs(l_blend.item() - expected_blend) < 1e-4

    # Materialized lora_head path also supports top-K KL cleanly.
    head_net = tst._net(w, serving=True, half=False, lora_head=True)
    head_net.model.forward = _boom
    l_head_kl = head_net.compute_loss(
        ids, labels, attention_mask=attn, trunk_hidden=trunk_h,
        topk_ids=topk_ids, topk_logprobs=topk_lp, kl_alpha=1.0)
    l_head_kl.backward()
    assert head_net.head_lora_b.grad is not None and head_net.head_lora_b.grad.abs().sum() > 0

    # Refusal when trunk trains.
    trunk_w = tnl.DiffLinear(tnl.MockLinear(w.d, w.d, "model.layers.0.self_attn.q_proj",
                                            dtype=torch.float32), r=2, compute_dtype=torch.float32)
    fast._wrappers.append(trunk_w)
    tst._raises(ValueError, lambda: fast.forward(ids, trunk_hidden=trunk_h), "while the trunk trains")
    print("[continual-mtp] NativeLlamaQLoRA trunk_hidden fast path + top-K KL PASSED")


# ---------------------------------------------------------------------------
# 3. Head-only KV preservation + failure-recovery VRAM cleanup in RealtimeQLoRA
# ---------------------------------------------------------------------------

def test_realtime_head_only_kv_and_failure_cleanup():
    # Head-only net: trunk_needs_grad() == False.
    class HeadOnlyStubNet(trt.StubNet):
        def __init__(self, fail_on_call=False):
            super().__init__()
            self.fail = fail_on_call
            self.events = []
            self.extra_seen = []

        def trunk_needs_grad(self):
            return False

        def offload_training_state(self):
            self.events.append("offload_idle")
            return True

        def restore_training_state(self):
            self.events.append("restore_idle")

        def compute_loss(self, input_ids, labels, attention_mask=None, chunk=0,
                         position_ids=None, seg_ids=None, mm=None,
                         trunk_hidden=None, topk_ids=None, topk_logprobs=None,
                         kl_alpha=1.0, kl_temperature=1.0):
            self.extra_seen.append((trunk_hidden, topk_ids, topk_logprobs, kl_alpha))
            if self.fail:
                raise RuntimeError("simulated OOM mid-ingest")
            return super().compute_loss(input_ids, labels, attention_mask, chunk,
                                        position_ids, seg_ids, mm)

    # (a) Head-only with offload_cache_when_training=False preserves KV cache
    # and allows disk_page_cache.
    net = HeadOnlyStubNet()
    rt = trt.make_rt(trt.RealtimeConfig(
        target_modules=[], train_mtp=True, offload_cache_when_training=False),
        net=net)
    gen = trt.StubGenerator(disk=True)
    rt.attach_generator(gen)
    th = torch.randn(6, 8)
    ti = torch.randint(0, 16, (6, 3))
    tl = torch.randn(6, 3)
    rt.ingest([{"input_ids": [1, 2, 3, 4, 5, 6],
                "labels": [-100, -100, 3, 4, 5, 6],
                "trunk_hidden": th, "topk_ids": ti, "topk_logprobs": tl}])
    assert gen.pagetable.resets == 0, "head-only must not flush main KV cache"
    assert net.extra_seen[0][0].shape == (1, 6, 8)
    assert net.extra_seen[0][1].shape == (1, 6, 3)

    # (b) Failure-recovery ordering: offload_idle runs BEFORE unpark_caches & unpark_aux.
    events = []
    fail_net = HeadOnlyStubNet(fail_on_call=True)
    fail_net.events = events
    rt2 = trt.make_rt(trt.RealtimeConfig(
        target_modules=[], train_mtp=True, offload_when_idle=True,
        offload_aux_when_training=True, offload_cache_when_training=True),
        net=fail_net)
    events.clear()

    class _MockParker:
        def __init__(self, tag):
            self.tag = tag
            self.parked = False

        def park(self):
            self.parked = True
            events.append(f"park_{self.tag}")

        def unpark(self):
            self.parked = False
            events.append(f"unpark_{self.tag}")

    gen2 = trt.StubGenerator()
    rt2._aux_parkers.append(_MockParker("aux"))
    rt2._cache_parkers.append((gen2, _MockParker("cache")))
    try:
        rt2.ingest([{"input_ids": [1, 2, 3, 4], "labels": [-100, 2, 3, 4]}])
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert "simulated OOM" in str(e)
    assert events == ["park_aux", "park_cache", "restore_idle",
                      "offload_idle", "unpark_cache", "unpark_aux"], events
    print("[continual-mtp] head-only KV preservation + failure-recovery cleanup order PASSED")


# ---------------------------------------------------------------------------
# 4. bake_mtp(), load_baked_mtp(), drift-free masters, rollback_mtp()
# ---------------------------------------------------------------------------

class _FakeSTC:
    """Minimal SafetensorsCollection stand-in for testing overlay load/strip."""

    def __init__(self, initial_map):
        self.tensor_file_map = dict(initial_map)
        self.added = []
        self.new_tensors = None

    def add_tensor_files(self, path, warn_if_override=True):
        self.added.append(path)
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                self.tensor_file_map[k] = path

    def set_new_tensors(self, d):
        self.new_tensors = d


def test_bake_mtp_drift_free_and_rollback():
    w = tst._world(seed=41)
    net = tst._net(w, serving=True, half=False, lora_head=False)
    wrappers = tst._attach_mtp(net, w, seed=43)

    # Record original weights before any bakes.
    orig_w = {wr.key: wr.linear.inner.get_weight_tensor().clone().float() for wr in wrappers}
    # Give each MockLinear lora_a_tensors / lora_b_tensors and device so
    # apply_to_native / clear_runtime_lora work cleanly.
    for wr in wrappers:
        wr.linear.lora_a_tensors = {}
        wr.linear.lora_b_tensors = {}
        wr.linear.device = torch.device("cpu")

    # Simulate a noisy 4-bit quantizer (quantizes to step 0.05) so generational
    # drift would be glaring if masters weren't kept clean in fp32!
    def noisy_quantize(linear, weight_fp32, bits, spec):
        step = 0.05 if bits < 16 else 0.0
        q = torch.round(weight_fp32 / step) * step if step > 0 else weight_fp32
        err = float((weight_fp32 - q).pow(2).mean().item())
        return err, {f"{linear.key}.weight": q.to(torch.float16).T.contiguous()}

    # Fake reload swaps each MockLinear's inner weight in place from baked_tensors.
    by_key = {wr.key: wr.linear for wr in wrappers}
    reload_log = []

    def fake_reload(mtp_model, baked_tensors, overlay_path):
        reload_log.append(overlay_path)
        for key, lin in by_key.items():
            wk = f"{key}.weight"
            if wk in baked_tensors:
                lin.inner._w = baked_tensors[wk].T.contiguous().float()
                lin.inner.get_weight_tensor = (lambda t=lin.inner._w: t)

    # Patch backbone runtime LoRA helpers so no CUDA extension import happens.
    orig_set = _nl.backbone.set_runtime_lora
    orig_clr = _nl.backbone.clear_runtime_lora
    _nl.backbone.set_runtime_lora = lambda lin, owner, a, b: (
        lin.lora_a_tensors.__setitem__(owner, a),
        lin.lora_b_tensors.__setitem__(owner, b),
    )
    _nl.backbone.clear_runtime_lora = lambda lin, owner: (
        lin.lora_a_tensors.pop(owner, None),
        lin.lora_b_tensors.pop(owner, None),
    )
    # Also ensure _bake_nl.backbone points to the same patched module.
    _bake_nl.backbone = _nl.backbone

    try:
        opt = torch.optim.AdamW(net.trainable_parameters(), lr=1e-2)
        state = MTPBakeState()
        mtp_model = types.SimpleNamespace(modules=[], config=None)

        with tempfile.TemporaryDirectory() as tmp:
            # --- Bake 1 ---
            # Simulate an optimizer step so Adam state is populated and runtime LoRA is set.
            ids, labels, attn = tst._batch(w)
            th = torch.randn(*ids.shape, w.d)
            loss = net.compute_loss(ids, labels, attention_mask=attn, trunk_hidden=th)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            net.apply_to_native()
            assert all(net in wr.linear.lora_a_tensors for wr in wrappers)

            delta1 = {wr.key: (wr.lora_a.detach() @ wr.lora_b.detach()) * wr.scale
                      for wr in wrappers}
            p1 = os.path.join(tmp, "bake1", "mtp.safetensors")
            rec1 = bake_mtp(
                net, mtp_model, state, opt=opt, out_path=p1, bits=4,
                quantize_fn=noisy_quantize, reload_fn=fake_reload, step=1)
            assert rec1["bake_id"] == 1 and os.path.isfile(p1)
            assert os.path.isfile(os.path.join(tmp, "bake1", "mtp_master.safetensors"))
            assert os.path.isfile(os.path.join(tmp, "bake1", "mtp_bake_meta.json"))
            # Zero runtime LoRA overhead after bake + lora_b reset + opt state cleared.
            for wr in wrappers:
                assert net not in wr.linear.lora_a_tensors, "MTP runtime LoRA must be cleared"
                assert wr.lora_b.abs().max().item() == 0.0
                assert wr.lora_a not in opt.state and wr.lora_b not in opt.state
                assert torch.allclose(state.masters[wr.key], orig_w[wr.key] + delta1[wr.key], atol=1e-5)

            # --- Transactional failure check ---
            with torch.no_grad():
                wrappers[0].lora_b.fill_(0.123)
            snap_master = state.masters[wrappers[0].key].clone()
            def _fail_quant(*a, **kw):
                raise RuntimeError("quant OOM")
            tst._raises(RuntimeError, lambda: bake_mtp(
                net, mtp_model, state, opt=opt, bits=4,
                quantize_fn=_fail_quant, reload_fn=fake_reload), "quant OOM")
            assert torch.equal(state.masters[wrappers[0].key], snap_master)
            assert abs(wrappers[0].lora_b[0, 0].item() - 0.123) < 1e-6

            # --- Bake 2: verify ZERO generational drift ---
            with torch.no_grad():
                for wr in wrappers:
                    wr.lora_b.normal_(std=0.05)
            delta2 = {wr.key: (wr.lora_a.detach() @ wr.lora_b.detach()) * wr.scale
                      for wr in wrappers}
            p2 = os.path.join(tmp, "bake2", "mtp.safetensors")
            rec2 = bake_mtp(
                net, mtp_model, state, opt=opt, out_path=p2, bits=4,
                quantize_fn=noisy_quantize, reload_fn=fake_reload, step=2)
            assert rec2["bake_id"] == 2
            for wr in wrappers:
                expected = orig_w[wr.key] + delta1[wr.key] + delta2[wr.key]
                assert torch.allclose(state.masters[wr.key], expected, atol=1e-5), \
                    "masters must accumulate exact deltas without generational quant drift"

            # --- load_baked_mtp strips stale EXL3/codebook subkeys ---
            stc = _FakeSTC({
                "mtp.fc.trellis": "base.safetensors",
                "mtp.fc.su": "base.safetensors",
                "mtp.fc.sv": "base.safetensors",
                "mtp.fc.mcg": "base.safetensors",
                "mtp.norm.weight": "base.safetensors",
            })
            n_loaded = load_baked_mtp(types.SimpleNamespace(stc=stc), p2)
            assert n_loaded == len(wrappers)
            assert "mtp.fc.trellis" not in stc.tensor_file_map
            assert "mtp.fc.mcg" not in stc.tensor_file_map
            assert stc.tensor_file_map["mtp.fc.weight"] == p2
            assert stc.tensor_file_map["mtp.norm.weight"] == "base.safetensors"

            # --- Rollback to bake1 and then to base ---
            rb1 = rollback_mtp(
                net, mtp_model, state, opt=opt, overlay_path=p1,
                master_path=os.path.join(tmp, "bake1", "mtp_master.safetensors"),
                reload_fn=fake_reload)
            assert rb1["rolled_back_to"] == p1
            for wr in wrappers:
                assert torch.allclose(state.masters[wr.key], orig_w[wr.key] + delta1[wr.key], atol=1e-5)

            rb0 = rollback_mtp(
                net, mtp_model, state, opt=opt, overlay_path=None, bits=16,
                quantize_fn=noisy_quantize, reload_fn=fake_reload)
            assert rb0["rolled_back_to"] == "base"
            for wr in wrappers:
                assert torch.allclose(state.masters[wr.key], orig_w[wr.key], atol=1e-5)
                assert torch.allclose(wr.linear.inner.get_weight_tensor(), orig_w[wr.key], atol=1e-2)
    finally:
        _nl.backbone.set_runtime_lora = orig_set
        _nl.backbone.clear_runtime_lora = orig_clr
    print("[continual-mtp] bake_mtp drift-free masters, overlay load, transactional safety, rollback PASSED")


# ---------------------------------------------------------------------------
# 5. Tail-window cropping (50k+), replay buffer, watchdog, ContinualMTP
# ---------------------------------------------------------------------------

def test_tail_window_50k_buffer_watchdog_and_controller():
    # (a) 50k-token agentic session cropped cleanly to 2048 tail tokens.
    t_long, d = 50000, 16
    ids_50k = list(range(t_long))
    labels_50k = [-100] * (t_long - 64) + ids_50k[-64:]
    # Encode exact position in trunk_hidden[:, 0] to verify slice alignment.
    th_50k = torch.arange(t_long, dtype=torch.float32).unsqueeze(-1).expand(t_long, d) / 1000.0
    ids_c, lbl_c, th_c, _, _ = tail_window_crop(
        ids_50k, labels_50k, max_window_tokens=2048, trunk_hidden=th_50k)
    assert len(ids_c) == 2048 and len(lbl_c) == 2048
    assert ids_c[-64:] == ids_50k[-64:]
    assert lbl_c[0] == -100
    assert lbl_c[-64:] == ids_50k[-64:]
    assert th_c.shape == (2048, d) and th_c.dtype == torch.float16
    assert abs(th_c[-1, 0].item() - (t_long - 1) / 1000.0) < 0.05

    # (b) Rejection-weighted replay + byte eviction.
    buf = ContinualMTPBuffer(max_bytes=50000, max_turns=10, low_accept_weight=4.0, seed=1)
    for i in range(6):
        rate = 0.05 if i == 0 else 0.99
        buf.add({"input_ids": [i, i + 1, i + 2], "labels": [-100, i + 1, i + 2]},
                accept_rate=rate)
    # Sample replay many times; turn 0 (low accept rate) should be drawn far
    # more often than turn 1 (high accept rate).
    counts = {i: 0 for i in range(6)}
    for _ in range(300):
        batch = buf.sample_batch(2, recent_fraction=0.5)
        for s in batch:
            counts[s["input_ids"][0]] += 1
    assert counts[0] > counts[1] * 2.0, f"expected low-accept turn 0 boosted: {counts}"

    # (c) Full ContinualMTP.step_idle() -> train -> auto-bake -> watchdog auto-rollback.
    class _StubRT:
        def __init__(self):
            self.step = 0
            self.ingests = []
            self.bakes = []
            self.rollbacks = []
            self._generators = []

        def attach_generator(self, g):
            self._generators.append(g)

        def ingest(self, samples, lr=None, lock_timeout=None):
            self.ingests.append(list(samples))
            self.step += 2
            return {"steps": 2, "samples": len(samples)}

        def bake_mtp(self, **kw):
            idx = len(self.bakes) + 1
            rec = {"bake_id": idx, "path": f"/tmp/fake_bake_{idx}/mtp.safetensors"}
            self.bakes.append(rec)
            return rec

        def rollback_mtp(self, overlay_path=None, **kw):
            rec = {"rolled_back_to": overlay_path or "base"}
            self.rollbacks.append(rec)
            return rec

    rt = _StubRT()
    cmtp = ContinualMTP(rt, ContinualMTPConfig(
        min_new_turns_to_train=2,
        train_batch_turns=3,
        bake_every_steps=2,
        watchdog_window=10,
        watchdog_min_turns=4,
        watchdog_max_drop=0.10,
    ))
    # Build healthy pre-bake acceptance baseline (~80%).
    for i in range(4):
        cmtp.record_turn([1, 2, 3, 4], [-100, -100, 3, 4], accepted=8, drafted=10)
    res1 = cmtp.step_idle()
    assert res1["trained"] is not None and res1["baked"] is not None
    assert res1["rolled_back"] is None and len(rt.bakes) == 1

    # Simulate regression after bake 1 (~30% acceptance for 4 turns).
    for i in range(4):
        info = cmtp.record_turn([1, 2, 3, 4], [-100, -100, 3, 4], accepted=3, drafted=10)
    assert info["should_rollback"] is True
    res2 = cmtp.step_idle()
    assert res2["rolled_back"] == {"rolled_back_to": "base"}
    assert res2["trained"] is None and len(rt.rollbacks) == 1
    print("[continual-mtp] 50k tail crop, rejection replay, watchdog auto-rollback PASSED")


# ---------------------------------------------------------------------------
# 6. Generator observer alignment (prefill + speculative decode + top-K + EOS)
# ---------------------------------------------------------------------------

def test_generator_observer_alignment():
    class _DummyRT:
        step = 0
        _generators = []
        def attach_generator(self, g): self._generators.append(g)

    cmtp = ContinualMTP(_DummyRT(), ContinualMTPConfig(
        max_window_tokens=16,
        capture_topk=3,
        min_assistant_tokens=3,
    ))
    gen = types.SimpleNamespace(mtp_observer=None)
    cmtp.attach_generator(gen)
    obs = gen.mtp_observer
    assert obs is not None

    d, v = 8, 20
    # Prompt [10, 11, 12, 13], assistant [14, 15, 16, 17].
    # Prefill sees [10, 11, 12] with hidden rows 0, 1, 2.
    job = types.SimpleNamespace(accepted_draft_tokens=2, rejected_draft_tokens=1)
    h_pf = torch.arange(3, dtype=torch.float32).unsqueeze(-1).expand(3, d)
    obs.on_prefill(job, torch.tensor([10, 11, 12]), h_pf)

    # Decode step 1: batch_ids=[13, 14] (1 draft accepted), bonus=15.
    # Logits row 0 predicted 14 (argmax=14), row 1 predicted 15 (argmax=15).
    logits1 = torch.full((2, v), -5.0)
    logits1[0, 14] = 10.0
    logits1[1, 15] = 10.0
    h_d1 = torch.tensor([3.0, 4.0]).unsqueeze(-1).expand(2, d)
    obs.on_decode_step(job, torch.tensor([13, 14]), h_d1, logits1, final_token=None)

    # Simulate requeue mid-generation -> capture carries over to rq_job!
    rq_job = types.SimpleNamespace(accepted_draft_tokens=2, rejected_draft_tokens=1)
    obs.on_job_requeue(job, rq_job)

    # Decode step 2 (EOS with bonus token 17): batch_ids=[15, 16], bonus=17.
    logits2 = torch.full((2, v), -5.0)
    logits2[0, 16] = 10.0
    logits2[1, 17] = 10.0
    h_d2 = torch.tensor([5.0, 6.0]).unsqueeze(-1).expand(2, d)
    obs.on_decode_step(rq_job, torch.tensor([15, 16]), h_d2, logits2, final_token=17)
    obs.on_job_complete(rq_job)

    assert cmtp.buffer.num_turns == 1
    s = cmtp.buffer.sample_batch(1)[0]
    assert s["input_ids"] == [10, 11, 12, 13, 14, 15, 16, 17]
    assert s["labels"] == [-100, -100, -100, -100, 14, 15, 16, 17]
    # trunk_hidden[0..6] = 0..6 (h[7] is zero sentinel, never read by shifted loss).
    assert s["trunk_hidden"][:7, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    # topk_ids[t, 0] (highest logit) predicts labels[t] for every assistant token!
    assert s["topk_ids"][4, 0].item() == 14
    assert s["topk_ids"][5, 0].item() == 15
    assert s["topk_ids"][6, 0].item() == 16
    assert s["topk_ids"][7, 0].item() == 17
    assert abs(cmtp.watchdog.rolling_rate() - 2 / 3) < 1e-6

    # Aborted job leaves nothing in flight or buffer.
    bad_job = types.SimpleNamespace(accepted_draft_tokens=0, rejected_draft_tokens=0)
    obs.on_prefill(bad_job, torch.tensor([1, 2]), torch.zeros(2, d))
    obs.on_job_abort(bad_job)
    assert id(bad_job) not in obs._inflight
    cmtp.detach_generator(gen)
    assert gen.mtp_observer is None
    print("[continual-mtp] Generator observer prefill/decode/top-K/requeue/EOS alignment PASSED")


def main():
    from util import run_timed
    run_timed([
        test_topk_kl_parity_and_gradcheck,
        test_trunk_hidden_fast_path_and_topk_in_native,
        test_realtime_head_only_kv_and_failure_cleanup,
        test_bake_mtp_drift_free_and_rollback,
        test_tail_window_50k_buffer_watchdog_and_controller,
        test_generator_observer_alignment,
    ], label="continual-mtp")
    print("\nAll continual-MTP checks passed.")


if __name__ == "__main__":
    main()
