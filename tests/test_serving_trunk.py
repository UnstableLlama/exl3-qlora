"""
CPU tests for head-only training over a frozen trunk
(``NativeLlamaQLoRA(serving_trunk=True)`` and the head-only no-grad shortcut
on the native trunk, ``exllamav3/training/native_llama.py``; the state tap
``backbone.serving_final_state``).

The point of ``serving_trunk`` is to train a head -- the LM output head's LoRA
and/or the MTP draft head -- on a load the differentiable trunk cannot run
(the inference CPU expert offload): the trunk's final-norm state is taken
from ``model.forward`` instead. These tests wire a tiny decoder both ways and
check that the two routes agree:

  * loss and head-adapter gradients through the serving route equal the
    native route's, on the SAME batch and SAME weights -- exactly (state
    exported in fp32) and to fp16 rounding (the real hook exports
    ``y.half()``), full rows and right-padded rows;
  * the serving "model" here is an independent plain-torch reference run
    under ``torch.inference_mode`` as the real ``Model.forward`` is, so the
    inference-tensor hand-off into autograd is exercised;
  * a head-only run on the NATIVE trunk no longer backpropagates through it
    (no grad on the state), while a trunk adapter turns the gradient back on;
  * the MTP head trains from the serving state identically to the native one;
  * batches the plain causal inference pass cannot reproduce are refused
    (packing, images, explicit positions, left padding), as are the
    constructor combinations that need a trunk gradient;
  * ``apply_to_native`` puts the head LoRA into the head Linear's runtime slot
    so that the serving head computes the training head's logits, re-applies
    without growing, and ``remove_from_native`` clears it.

No GPU, no compiled extension, no real model: the REAL inference forward is
not run here (it needs the extension). That half -- that ``Model.forward``'s
export hook yields the state the native trunk computes -- is the on-box gate.

Run:  python tests/test_serving_trunk.py
"""

from __future__ import annotations
import os
import sys
import types
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_native_llama as tnl   # noqa: E402  (loads the training modules)

_nl = tnl._nl
backbone = _nl.backbone
NativeLlamaQLoRA = tnl.NativeLlamaQLoRA
DiffLinear = tnl.DiffLinear

NORM_KEY = "model.norm"


class FakeServingModel:
    """Stands in for a loaded ``exllamav3.Model``: ``forward`` runs an
    INDEPENDENT plain-torch decoder (tnl._ref_block; causal, no padding mask,
    positions 0..t-1 -- what the inference forward does) under inference_mode
    and exports the final-norm state through the ``export_state_norm_keys``
    hook, as modules/rmsnorm.py does."""

    loaded_tp = False

    def __init__(self, table, blocks, final_w, vocab, half=True):
        self.table, self.blocks, self.final_w = table, blocks, final_w
        self.vocab, self.half = vocab, half
        self.calls = []

    def forward(self, input_ids, params=None):
        with torch.inference_mode():
            self.calls.append(dict(params))
            b, t = input_ids.shape
            x = self.table.weight[input_ids].float()
            pos = torch.arange(t).unsqueeze(0).expand(b, t)
            for meta, w in self.blocks:
                x = tnl._ref_block(meta, w, x, pos)
            y = tnl._ref_rmsnorm(x, self.final_w, 1e-5)
            if NORM_KEY in params.get("export_state_norm_keys", ()):
                params.setdefault("export_states", []).append(y.half() if self.half else y)
            n = params.get("last_tokens_only") or t
            return torch.zeros(b, n, self.vocab)


def _world(seed=11, d=16, nq=4, nkv=2, hd=8, inter=32, V=48, r=3, n_blocks=2):
    """Shared frozen weights for both routes: trunk blocks, embedding table,
    final norm, head weight, and one set of head-LoRA values."""
    torch.manual_seed(seed)
    built = [tnl._build_block(d, nq, nkv, hd, inter, dtype=torch.float32, r=0)
             for _ in range(n_blocks)]
    table = nn.Embedding(V, d)
    table.weight.requires_grad_(False)
    return types.SimpleNamespace(
        d=d, V=V, r=r, built=built, table=table,
        final_w=1.0 + 0.1 * torch.randn(d),
        head_w=torch.randn(d, V) * 0.2,
        lora_a=torch.randn(d, r) * 0.3,
        lora_b=torch.randn(r, V) * 0.3,
        dims=(d, nq, nkv, hd, inter))


def _net(w, serving, half=True, lora_head=True):
    net = tnl._headless_net()
    nn.Module.__init__(net)
    net.compute_dtype = torch.float32
    net.attn_impl = "eager"
    net._flash_ok = False
    net.gradient_checkpointing = False
    net.use_liger = False
    net.offload_activations = False
    net.head_pre_scale = 1.0
    net._adapters_off = False
    net._qa_state = None
    net.embed_weight = None
    net.embed_lora_a = net.embed_lora_b = None
    net.embed = types.SimpleNamespace(embedding=w.table)
    net.embed_norm_spec = None
    net._deepstack = {}
    net._bidir_mm = False
    net.has_gdn = net.has_shortconv = net.has_ple = False
    net.has_mrope = False
    net.hc_mult = 0
    net.final_mixer_spec = None
    net.final_norm_spec = tnl._spec(w.final_w, eps=1e-5)
    net.final_norm = types.SimpleNamespace(key=NORM_KEY)
    net._ple = {}
    net._ple_modules = {}
    net.qsa_threshold = None
    net.device = torch.device("cpu")
    net._head_device = torch.device("cpu")
    net.mtp = None
    net._mtp_wrappers = []
    net._wrappers = []
    # -- the LM head: frozen weight + (optionally) a LoRA --
    net.train_head = False
    net.head_weight = None
    net.lora_head = bool(lora_head)
    net.head_lora_a = net.head_lora_b = None
    if lora_head:
        net.head_lora_a = nn.Parameter(w.lora_a.clone())
        net.head_lora_b = nn.Parameter(w.lora_b.clone())
    net._module_lora_scale = 2.0
    net.lm_head_weight_fn = lambda: (lambda: w.head_w)
    net.final_softcap = 0.0
    net.head_vocab_chunk = 0
    net._head_slice = None
    net.serving_trunk = bool(serving)
    if serving:
        # No trunk entries at all on the serving route.
        net.blocks, net._block_meta, net._block_devices = [], [], []
        net.model = FakeServingModel(
            w.table, [(meta, refw) for _, meta, refw, _ in w.built], w.final_w, w.V,
            half=half)
    else:
        net.blocks = [e for e, _, _, _ in w.built]
        net._block_meta = [m for _, m, _, _ in w.built]
        net._block_devices = [torch.device("cpu")] * len(w.built)
        net.model = None
    net.train()
    return net


def _batch(w, b=3, t=9, pad_rows=()):
    ids = torch.randint(1, w.V, (b, t))
    labels = ids.clone()
    labels[:, :3] = -100                       # masked "prompt"
    attn = torch.ones(b, t, dtype=torch.long)
    for row, n_pad in pad_rows:
        ids[row, t - n_pad:] = 0
        labels[row, t - n_pad:] = -100
        attn[row, t - n_pad:] = 0
    return ids, labels, attn


def _loss_and_grads(net, ids, labels, attn):
    net.zero_grad(set_to_none=True)
    loss = net.compute_loss(ids, labels, attention_mask=attn)
    loss.backward()
    return float(loss.detach()), net.head_lora_a.grad.clone(), net.head_lora_b.grad.clone()


def test_lora_head_loss_and_grads_match_native_trunk():
    w = _world()
    native = _net(w, serving=False)
    for half, tol_loss, tol_grad, label in ((False, 2e-5, 2e-5, "fp32 state"),
                                            (True, 5e-3, 5e-3, "fp16 state (the real hook)")):
        serving = _net(w, serving=True, half=half)
        for pad_rows, plabel in (((), "full rows"), (((1, 3), (2, 5)), "right-padded rows")):
            torch.manual_seed(5)
            ids, labels, attn = _batch(w, pad_rows=pad_rows)
            mask = attn if pad_rows else None
            ln, ga_n, gb_n = _loss_and_grads(native, ids, labels, mask)
            ls, ga_s, gb_s = _loss_and_grads(serving, ids, labels, mask)
            assert abs(ln - ls) < tol_loss * max(1.0, abs(ln)), \
                f"{label}, {plabel}: loss native {ln} vs serving {ls}"
            for gn, gs, name in ((ga_n, ga_s, "A"), (gb_n, gb_s, "B")):
                assert gn.abs().sum() > 0, f"zero native grad on head LoRA {name}"
                err = (gn - gs).abs().max().item() / gn.abs().max().item()
                assert err < tol_grad, f"{label}, {plabel}: head LoRA {name} grad rel err {err}"
            print(f"[serving-trunk] {label}, {plabel}: loss {ln:.6f} vs {ls:.6f}, "
                  f"head LoRA grads match")
        call = serving.model.calls[-1]
        assert call["last_tokens_only"] == 1, "the head pass must be cut to one position"
        assert call["export_state_norm_keys"] == {NORM_KEY}
    print("[serving-trunk] LM-head loss + gradients: serving route == native route PASSED")


def test_head_only_native_trunk_runs_without_grad():
    # Head-only on the NATIVE trunk: the state is a constant (no backward
    # through the blocks); the head LoRA still gets its gradient. A trainable
    # trunk adapter turns the trunk gradient back on.
    w = _world(seed=3)
    net = _net(w, serving=False)
    ids, labels, _ = _batch(w)
    assert not net.trunk_needs_grad() and net.head_trainable()
    hidden = net.forward(ids)
    assert not hidden.requires_grad, "head-only: the trunk must run under no_grad"
    _, ga, gb = _loss_and_grads(net, ids, labels, None)
    assert ga.abs().sum() > 0 and gb.abs().sum() > 0

    # Nothing trainable at all: unchanged behaviour (grad stays enabled).
    plain = _net(w, serving=False, lora_head=False)
    assert not plain.head_trainable() and not plain.trunk_needs_grad()

    # A trunk adapter that trains: gradient flows through the trunk again.
    d = w.d
    trunk_w = DiffLinear(tnl.MockLinear(d, d, "model.layers.0.self_attn.q_proj",
                                        dtype=torch.float32), r=2, compute_dtype=torch.float32)
    net._wrappers = [trunk_w]
    assert net.trunk_needs_grad()
    trunk_w.lora_a.requires_grad_(False)
    trunk_w.lora_b.requires_grad_(False)
    assert not net.trunk_needs_grad()
    # An embedding-side trainable also needs the trunk gradient.
    net._wrappers = []
    net.embed_lora_a = nn.Parameter(torch.zeros(w.V, 2))
    assert net.trunk_needs_grad()
    print("[serving-trunk] head-only native trunk: no grad through the blocks PASSED")


def _attach_mtp(net, w, seed=21):
    """A one-block MTP head (Qwen3.5 layout), fresh wrappers per net but
    identical values across nets (same seed)."""
    torch.manual_seed(seed)
    d, nq, nkv, hd, inter = w.dims
    r = w.r
    entry, meta, _, _ = tnl._build_block(d, nq, nkv, hd, inter, dtype=torch.float32, r=r)
    fc = DiffLinear(tnl.MockLinear(2 * d, d, "mtp.fc", dtype=torch.float32), r=r,
                    compute_dtype=torch.float32)
    wrappers = [fc, entry.q_proj, entry.k_proj, entry.v_proj, entry.o_proj,
                entry.gates[0], entry.ups[0], entry.downs[0]]
    with torch.no_grad():
        for x in wrappers:
            x.lora_b.normal_(std=0.05)
    nh, ne, nf = (tnl._ns_norm(d, torch.float32) for _ in range(3))
    net.mtp = types.SimpleNamespace(
        fc=fc, blocks=[entry],
        norm_hidden_spec=tnl._spec(nh.weight), norm_embed_spec=tnl._spec(ne.weight),
        final_norm_spec=tnl._spec(nf.weight))
    net._mtp_block_meta = [meta]
    net._mtp_device = torch.device("cpu")
    net._mtp_wrappers = wrappers
    net._wrappers = list(wrappers)
    net.mtp_loss_weight = 1.0
    return wrappers


def test_mtp_head_trains_from_serving_state():
    w = _world(seed=17)
    native = _net(w, serving=False, lora_head=False)
    serving = _net(w, serving=True, half=False, lora_head=False)
    wn = _attach_mtp(native, w)
    ws = _attach_mtp(serving, w)
    torch.manual_seed(9)
    ids, labels, attn = _batch(w, pad_rows=((0, 2),))
    assert not native.trunk_trainable() and not serving.trunk_trainable()

    hn, mn = native.forward(ids, attn, mtp=True)
    hs, ms = serving.forward(ids, attn, mtp=True)
    assert not hn.requires_grad and not hs.requires_grad
    real = attn.bool()
    assert (hn - hs)[real].abs().max().item() < 1e-4, "trunk state differs on real tokens"
    assert (mn - ms)[real].abs().max().item() < 1e-4, "MTP state differs on real tokens"

    ln = native.compute_loss(ids, labels, attention_mask=attn)
    ls = serving.compute_loss(ids, labels, attention_mask=attn)
    assert abs(float(ln) - float(ls)) < 1e-4, (float(ln), float(ls))
    assert set(serving.last_losses) == {"mtp"}, "head-only: the head's loss alone"
    ln.backward()
    ls.backward()
    for a, b in zip(wn, ws):
        assert b.lora_b.grad is not None and b.lora_b.grad.abs().sum() > 0, b.linear.key
        err = (a.lora_b.grad - b.lora_b.grad).abs().max().item()
        assert err < 1e-4, f"MTP adapter grad differs on {b.linear.key}: {err}"
    print("[serving-trunk] MTP head: serving state == native state, same loss + grads PASSED")


def _raises(exc, fn, match):
    try:
        fn()
    except exc as e:
        assert match in str(e), f"expected {match!r} in {e!s}"
        return
    raise AssertionError(f"expected {exc.__name__} matching {match!r}")


def test_serving_trunk_refusals():
    w = _world(seed=2)
    net = _net(w, serving=True)
    ids, labels, attn = _batch(w)
    _raises(ValueError, lambda: net.forward(ids, seg_ids=torch.zeros_like(ids)), "packing")
    _raises(ValueError, lambda: net.forward(ids, mm={"index": ids}), "image")
    _raises(ValueError, lambda: net.forward(ids, position_ids=torch.zeros_like(ids)),
            "position_ids")
    left = attn.clone()
    left[0, :2] = 0
    _raises(ValueError, lambda: net.forward(ids, left), "RIGHT-padded")

    # The state tap itself.
    fn = types.SimpleNamespace(key=NORM_KEY)
    model = net.model
    other = types.SimpleNamespace(key="model.other_norm")
    _raises(RuntimeError, lambda: backbone.serving_final_state(model, other, ids),
            "exported no state")
    model.loaded_tp = True
    _raises(RuntimeError, lambda: backbone.serving_final_state(model, fn, ids), "tensor-parallel")
    model.loaded_tp = False
    out = backbone.serving_final_state(model, fn, ids)
    assert out.shape == (*ids.shape, w.d) and not torch.is_inference(out)

    # Constructor: combinations that need a gradient through the trunk, before
    # anything touches the model.
    mk = lambda **kw: NativeLlamaQLoRA(None, serving_trunk=True, **kw)   # noqa: E731
    _raises(ValueError, lambda: mk(target_modules=["q_proj"], lora_head=True), "target_modules")
    _raises(ValueError, lambda: mk(lora_head=True, lora_embed=True), "lora_embed")
    _raises(ValueError, lambda: mk(lora_head=True, train_embeddings=True), "train_embeddings")
    _raises(ValueError, lambda: mk(lora_head=True, trainable_tokens=[3]), "trainable_tokens")
    _raises(ValueError, lambda: mk(), "nothing to train")
    print("[serving-trunk] unsupported batches / combinations are refused PASSED")


def test_head_lora_reaches_the_serving_head():
    w = _world(seed=8)
    net = _net(w, serving=True)
    head = types.SimpleNamespace(lora_a_tensors={}, lora_b_tensors={},
                                 device=torch.device("cpu"))
    net.lm_head = head

    def set_slot(linear, owner, a, b):
        linear.lora_a_tensors[owner] = a.to(linear.device)
        linear.lora_b_tensors[owner] = b.to(linear.device)

    def clear_slot(linear, owner):
        linear.lora_a_tensors.pop(owner, None)
        linear.lora_b_tensors.pop(owner, None)

    orig = backbone.set_runtime_lora, backbone.clear_runtime_lora
    backbone.set_runtime_lora, backbone.clear_runtime_lora = set_slot, clear_slot
    try:
        hs = torch.randn(7, w.d)
        train_logits = hs @ w.head_w + net._module_lora_scale * (
            (hs @ net.head_lora_a.detach()) @ net.head_lora_b.detach())

        def served():
            # modules/linear.py apply_lora: x += (x_in @ A.T) @ B, A stored [r, in].
            a, b = head.lora_a_tensors[net].float(), head.lora_b_tensors[net].float()
            assert a.shape == (w.r, w.d) and b.shape == (w.r, w.V)
            return hs @ w.head_w + (hs @ a.T) @ b

        net.apply_to_native()
        assert (served() - train_logits).abs().max().item() < 5e-3
        net.apply_to_native()                      # every ingest re-applies
        assert head.lora_a_tensors[net].shape[0] == w.r, "re-apply must not grow the slot"
        assert (served() - train_logits).abs().max().item() < 5e-3
        # scaling interpolates the delta.
        net.apply_to_native(scaling=0.5)
        half = hs @ w.head_w + 0.5 * (train_logits - hs @ w.head_w)
        assert (served() - half).abs().max().item() < 5e-3

        # Trained head token columns share the owner's slot: the two stack.
        net._native_head_slot = None
        n = 2
        set_slot(head, net, torch.zeros(n, w.d, dtype=torch.float16),
                 torch.zeros(n, w.V, dtype=torch.float16))
        net._apply_head_lora_to_native(1.0)
        assert head.lora_a_tensors[net].shape == (n + w.r, w.d)
        assert head.lora_b_tensors[net].shape == (n + w.r, w.V)

        net.remove_from_native()
        assert net not in head.lora_a_tensors and net not in head.lora_b_tensors
        assert not net._native_head_lora
    finally:
        backbone.set_runtime_lora, backbone.clear_runtime_lora = orig
    print("[serving-trunk] head LoRA: runtime slot reproduces the training head PASSED")


def test_lora_head_with_padded_in_features():
    """An EXL3 LM head pads in_features to a multiple of 128 when hidden_size
    isn't one; _head_loss and _head_logits must zero-extend the unpadded
    final-norm state to match w and head_lora_a (mirroring Linear.forward)."""
    w = _world(seed=13)
    pad = 4
    w_pad = torch.cat([w.head_w, torch.zeros(pad, w.V)], dim=0)
    a_pad = torch.cat([w.lora_a, torch.zeros(pad, w.r)], dim=0)
    ref = _net(w, serving=True, half=False)
    padded = _net(w, serving=True, half=False)
    padded.lm_head_weight_fn = lambda: (lambda: w_pad)
    padded.head_lora_a = nn.Parameter(a_pad.clone())
    padded.head_lora_b = nn.Parameter(w.lora_b.clone())

    torch.manual_seed(6)
    ids, labels, attn = _batch(w)
    lr, ga_r, gb_r = _loss_and_grads(ref, ids, labels, attn)
    lp, ga_p, gb_p = _loss_and_grads(padded, ids, labels, attn)
    assert abs(lr - lp) < 1e-5, (lr, lp)
    assert (ga_p[:w.d] - ga_r).abs().max().item() < 1e-5
    assert ga_p[w.d:].abs().max().item() == 0.0, "padded rows must receive zero grad"
    assert (gb_p - gb_r).abs().max().item() < 1e-5
    with torch.no_grad():
        assert (ref.logits(ids, attn) - padded.logits(ids, attn)).abs().max().item() < 1e-5
    print("[serving-trunk] padded LM head in_features: loss + grads + logits match PASSED")


def main():
    from util import run_timed
    run_timed([
        test_lora_head_loss_and_grads_match_native_trunk,
        test_head_only_native_trunk_runs_without_grad,
        test_mtp_head_trains_from_serving_state,
        test_serving_trunk_refusals,
        test_head_lora_reaches_the_serving_head,
        test_lora_head_with_padded_in_features,
    ], label="serving-trunk")
    print("\nAll serving-trunk head-only checks passed.")


if __name__ == "__main__":
    main()
