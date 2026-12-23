"""
CPU tests for the transformers-free differentiable Llama forward
(``exllamav3/training/native_llama.py``).

No GPU, no compiled extension, no transformers, no real model: this loads the
training modules under a synthetic package (so their relative imports resolve
without importing the full exllamav3 package, which would build the CUDA ext),
mocks the EXL3 linears as frozen random weights, and checks:

  * ``DiffLinear`` reproduces ``x @ W + scale·x@A@B`` and gradchecks, with the
    frozen base receiving no gradient;
  * a single decoder block's forward matches an independent plain-torch
    reference (RMSNorm + GQA/NeoX-RoPE attention + SwiGLU + residuals);
  * backprop through the block + a fused-CE head reaches the LoRA adapters in
    every projection while leaving the base weights untouched.

Run:  python tests/test_native_llama.py
"""

from __future__ import annotations
import os
import sys
import types
import importlib.util
import torch
import torch.nn as nn
import torch.nn.functional as F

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


_qll = _load("qlora_linear")
_fce = _load("fused_ce")
_nl = _load("native_llama")
DiffLinear = _nl.DiffLinear
NativeLlamaQLoRA = _nl.NativeLlamaQLoRA
_rotate_half_neox = _nl._rotate_half_neox
fused_linear_cross_entropy = _fce.fused_linear_cross_entropy


# ----------------------------------------------------------------------------
# Mock EXL3 linear: a frozen random weight masquerading as a trellis layer.
# ----------------------------------------------------------------------------
class _MockInner:
    def __init__(self, weight):
        self._w = weight                 # [in, out], frozen
        self.trellis = weight            # device inference
        self.bias = None

    def get_weight_tensor(self):
        return self._w

    def get_bias_tensor(self):
        return None


class MockLinear(nn.Module):
    def __init__(self, in_features, out_features, key, scale=0.05, dtype=torch.float64):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.key = key
        self.device = torch.device("cpu")
        w = torch.randn(in_features, out_features, dtype=dtype) * scale
        self.register_buffer("frozen_weight", w)
        self.inner = _MockInner(self.frozen_weight)
        self.lora_a_tensors = {}
        self.lora_b_tensors = {}


def _ns_norm(dim, dtype=torch.float64):
    ns = types.SimpleNamespace()
    ns.weight = nn.Parameter(1.0 + 0.02 * torch.randn(dim, dtype=dtype), requires_grad=False)
    return ns


# ----------------------------------------------------------------------------
# Independent plain-torch reference for one Llama decoder block.
# ----------------------------------------------------------------------------
def _ref_rmsnorm(x, w, eps):
    var = x.float().pow(2).mean(-1, keepdim=True) + eps
    return (x.float() * torch.rsqrt(var)) * w.float()


def _ref_rope(x, inv_freq, positions):
    # x: [b,t,nh,hd]
    freqs = positions.float().unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    emb = torch.cat((freqs, freqs), -1)
    cos = emb.cos().unsqueeze(2)
    sin = emb.sin().unsqueeze(2)
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def _ref_block(meta, weights, hidden, positions):
    eps_a, eps_m = meta["attn_eps"], meta["mlp_eps"]
    nq, nkv, hd = meta["num_q_heads"], meta["num_kv_heads"], meta["head_dim"]
    sm = meta["sm_scale"]
    inv_freq = meta["inv_freq"]
    b, t, _ = hidden.shape

    normed = _ref_rmsnorm(hidden, weights["attn_norm"], eps_a)
    q = (normed @ weights["q"]).view(b, t, nq, hd)
    k = (normed @ weights["k"]).view(b, t, nkv, hd)
    v = (normed @ weights["v"]).view(b, t, nkv, hd)
    q = _ref_rope(q, inv_freq, positions)
    k = _ref_rope(k, inv_freq, positions)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    rep = nq // nkv
    k = k.repeat_interleave(rep, 1)
    v = v.repeat_interleave(rep, 1)
    scores = (q @ k.transpose(-1, -2)) * sm
    mask = torch.triu(torch.full((t, t), float("-inf"), dtype=scores.dtype), 1)
    scores = scores + mask
    ctx = torch.softmax(scores, -1) @ v
    ctx = ctx.transpose(1, 2).reshape(b, t, nq * hd)
    hidden = hidden + ctx @ weights["o"]

    normed2 = _ref_rmsnorm(hidden, weights["mlp_norm"], eps_m)
    a = F.silu(normed2 @ weights["gate"]) * (normed2 @ weights["up"])
    hidden = hidden + a @ weights["down"]
    return hidden


def _spec(weight, eps=1e-5, bias=0.0, scale=1.0):
    # Mirror of backbone.norm_spec (weight None = unweighted).
    return {"weight": weight, "eps": eps, "bias": bias, "scale": scale}


def _ref_rmsnorm_b(x, w, eps, bias):
    # RMSNorm with optional (weight + bias); w=None => unweighted (Gemma v-norm).
    var = x.float().pow(2).mean(-1, keepdim=True) + eps
    xn = x.float() * torch.rsqrt(var)
    if w is None:
        return xn
    return xn * (w.float() + bias) if bias != 0.0 else xn * w.float()


def _ref_block_gemma(meta, weights, hidden, positions, feats):
    """Independent reference for a block with the Gemma/Qwen3 features enabled:
    (1+w) norms, per-head q/k/v norm, sliding-window mask, attn softcap, GeGLU,
    and sandwich post-norms (x = x + post_norm(sublayer_out))."""
    eps_a, eps_m = meta["attn_eps"], meta["mlp_eps"]
    nq, nkv, hd = meta["num_q_heads"], meta["num_kv_heads"], meta["head_dim"]
    sm, inv_freq = meta["sm_scale"], meta["inv_freq"]
    window, softcap = meta["sliding_window"], meta["softcap"]
    bias = weights["norm_bias"]
    b, t, _ = hidden.shape

    normed = _ref_rmsnorm_b(hidden, weights["attn_norm"], eps_a, bias)
    q = (normed @ weights["q"]).view(b, t, nq, hd)
    k = (normed @ weights["k"]).view(b, t, nkv, hd)
    v = (normed @ weights["v"]).view(b, t, nkv, hd)
    if feats.get("qk_norm"):
        q = _ref_rmsnorm_b(q, weights["q_norm"], eps_a, bias)
        k = _ref_rmsnorm_b(k, weights["k_norm"], eps_a, bias)
    if feats.get("v_norm"):
        v = _ref_rmsnorm_b(v, None, eps_a, 0.0)
    if inv_freq is not None:                     # None = NoPE layer (AFMoE)
        q = _ref_rope(q, inv_freq, positions)
        k = _ref_rope(k, inv_freq, positions)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    rep = nq // nkv
    k = k.repeat_interleave(rep, 1)
    v = v.repeat_interleave(rep, 1)
    scores = (q @ k.transpose(-1, -2)) * sm
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    mask = torch.zeros(t, t, dtype=scores.dtype)
    mask.masked_fill_(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
    if window and window > 0:
        mask.masked_fill_(torch.tril(torch.ones(t, t, dtype=torch.bool), -window), float("-inf"))
    scores = scores + mask
    ctx = torch.softmax(scores, -1) @ v
    ctx = ctx.transpose(1, 2).reshape(b, t, nq * hd)
    if feats.get("full_gate"):
        # AFMoE full-width output gate: sigmoid(g_proj(normed)) on the
        # flattened context, before o_proj.
        ctx = ctx * torch.sigmoid((normed @ weights["g"]).float())
    if feats.get("headwise_gate"):
        # Spark-X2.5 headwise output gate: one sigmoid scalar per q head
        # (g_proj(normed) is [b, t, nq]), broadcast over head_dim, before
        # o_proj -- the inference mul_sigmoid_broadcast_ kernel.
        hg = torch.sigmoid((normed @ weights["g"]).float())       # [b,t,nq]
        ctx = (ctx.view(b, t, nq, hd) * hg.unsqueeze(-1)).reshape(b, t, nq * hd)
    attn_out = ctx @ weights["o"]
    if feats.get("post_norm"):
        hidden = hidden + _ref_rmsnorm_b(attn_out, weights["attn_post"], eps_a, bias)
    else:
        hidden = hidden + attn_out

    normed2 = _ref_rmsnorm_b(hidden, weights["mlp_norm"], eps_m, bias)
    actfn = F.silu if meta["activation"] == "silu" \
        else (lambda z: F.gelu(z, approximate="tanh"))
    a = actfn(normed2 @ weights["gate"]) * (normed2 @ weights["up"])
    mlp_out = a @ weights["down"]
    if feats.get("post_norm"):
        hidden = hidden + _ref_rmsnorm_b(mlp_out, weights["mlp_post"], eps_m, bias)
    else:
        hidden = hidden + mlp_out
    if meta.get("layer_scalar") is not None:
        hidden = hidden * meta["layer_scalar"]
    return hidden


def _build_block(d, nq, nkv, hd, inter, dtype=torch.float64, r=0, *,
                 qk_norm=False, v_norm=False, post_norm=False,
                 activation="silu", window=-1, softcap=0.0, norm_bias=0.0,
                 layer_scalar=None, full_gate=False, nope=False,
                 headwise_gate=False):
    """Build a synthetic block + matching reference weights. Flags toggle the
    Gemma/Qwen3 features so one builder covers the plain and extended paths."""
    norm_a = _ns_norm(d, dtype)
    norm_m = _ns_norm(d, dtype)
    lins = {
        "q": MockLinear(d, nq * hd, "blk.self_attn.q_proj", dtype=dtype),
        "k": MockLinear(d, nkv * hd, "blk.self_attn.k_proj", dtype=dtype),
        "v": MockLinear(d, nkv * hd, "blk.self_attn.v_proj", dtype=dtype),
        "o": MockLinear(nq * hd, d, "blk.self_attn.o_proj", dtype=dtype),
        "gate": MockLinear(d, inter, "blk.mlp.gate_proj", dtype=dtype),
        "up": MockLinear(d, inter, "blk.mlp.up_proj", dtype=dtype),
        "down": MockLinear(inter, d, "blk.mlp.down_proj", dtype=dtype),
    }
    entry = types.SimpleNamespace()
    entry.attn_norm_spec = _spec(norm_a.weight, bias=norm_bias)
    entry.mlp_norm_spec = _spec(norm_m.weight, bias=norm_bias)
    # Optional per-head q/k/v norms (q/k weighted; v unweighted, as in Gemma).
    qn = nn.Parameter(1.0 + 0.02 * torch.randn(hd, dtype=dtype), requires_grad=False)
    kn = nn.Parameter(1.0 + 0.02 * torch.randn(hd, dtype=dtype), requires_grad=False)
    entry.q_norm_spec = _spec(qn, bias=norm_bias) if qk_norm else None
    entry.k_norm_spec = _spec(kn, bias=norm_bias) if qk_norm else None
    entry.v_norm_spec = _spec(None) if v_norm else None
    # Optional sandwich post-norms.
    pa = _ns_norm(d, dtype)
    pm = _ns_norm(d, dtype)
    entry.attn_post_spec = _spec(pa.weight, bias=norm_bias) if post_norm else None
    entry.mlp_post_spec = _spec(pm.weight, bias=norm_bias) if post_norm else None
    entry.q_proj = DiffLinear(lins["q"], r=r, compute_dtype=dtype)
    entry.k_proj = DiffLinear(lins["k"], r=r, compute_dtype=dtype)
    entry.v_proj = DiffLinear(lins["v"], r=r, compute_dtype=dtype)
    entry.o_proj = DiffLinear(lins["o"], r=r, compute_dtype=dtype)
    entry.gates = [DiffLinear(lins["gate"], r=r, compute_dtype=dtype)]
    entry.ups = [DiffLinear(lins["up"], r=r, compute_dtype=dtype)]
    entry.downs = [DiffLinear(lins["down"], r=r, compute_dtype=dtype)]
    # AFMoE full-width attention output gate (its own linear on the block
    # input; the checkpoint keys it self_attn.gate_proj).
    assert not (full_gate and headwise_gate)
    if full_gate:
        lins["g"] = MockLinear(d, nq * hd, "blk.self_attn.gate_proj", dtype=dtype)
        entry.g_proj = DiffLinear(lins["g"], r=r, compute_dtype=dtype)
    elif headwise_gate:
        # Spark-X2.5 headwise gate: [hidden, nq] (the checkpoint keys it
        # self_attn.g_proj; fp16, unquantized on the real model).
        lins["g"] = MockLinear(d, nq, "blk.self_attn.g_proj", dtype=dtype)
        entry.g_proj = DiffLinear(lins["g"], r=r, compute_dtype=dtype)
    else:
        entry.g_proj = None

    inv_freq = None if nope else \
        1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=dtype) / hd))
    meta = {
        "num_q_heads": nq, "num_kv_heads": nkv, "head_dim": hd,
        "sm_scale": hd ** -0.5, "attn_eps": 1e-5, "mlp_eps": 1e-5,
        "inv_freq": inv_freq, "attn_factor": 1.0,
        "sliding_window": window, "softcap": softcap, "activation": activation,
        "use_k_as_v": False, "layer_scalar": layer_scalar,
        "full_gate": full_gate, "headwise_gate": headwise_gate,
    }
    ref_weights = {
        "attn_norm": norm_a.weight, "mlp_norm": norm_m.weight,
        "q": lins["q"].frozen_weight, "k": lins["k"].frozen_weight,
        "v": lins["v"].frozen_weight, "o": lins["o"].frozen_weight,
        "gate": lins["gate"].frozen_weight, "up": lins["up"].frozen_weight,
        "down": lins["down"].frozen_weight,
        "q_norm": qn, "k_norm": kn, "attn_post": pa.weight, "mlp_post": pm.weight,
        "norm_bias": norm_bias,
    }
    if full_gate or headwise_gate:
        ref_weights["g"] = lins["g"].frozen_weight
    return entry, meta, ref_weights, lins


def _headless_net():
    # We only need the bound helper methods (_rmsnorm/_apply_rope/_attn_bias/
    # _block_forward); none touch construction-time state.
    return NativeLlamaQLoRA.__new__(NativeLlamaQLoRA)


def test_difflinear_matches_reference_and_gradchecks():
    torch.manual_seed(0)
    d_in, d_out, r = 6, 8, 3
    lin = MockLinear(d_in, d_out, "x", dtype=torch.float64)
    dl = DiffLinear(lin, r=r, alpha=2.0 * r, compute_dtype=torch.float64)
    with torch.no_grad():
        dl.lora_b.copy_(torch.randn(r, d_out, dtype=torch.float64) * 0.1)

    x = torch.randn(4, d_in, dtype=torch.float64)
    y = dl(x)
    # Adapters are fp32 master weights; EXL3LoRAFunction casts them to the input
    # dtype internally, so the fp64 reference casts them to double too.
    a64 = dl.lora_a.detach().double()
    b64 = dl.lora_b.detach().double()
    ref = x @ lin.frozen_weight + dl.scale * (x @ a64 @ b64)
    assert torch.allclose(y, ref, atol=1e-10), "DiffLinear forward mismatch"

    # gradcheck wrt input and adapters (all fp64 for numerical stability); the
    # base weight is a constant supplied through the weight_fn closure.
    def f(x_, a_, b_):
        return _qll.EXL3LoRAFunction.apply(
            x_, a_, b_, None, dl.scale, lambda: lin.frozen_weight
        )
    a = a64.clone().requires_grad_(True)
    b = b64.clone().requires_grad_(True)
    xin = x.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(f, (xin, a, b), eps=1e-6, atol=1e-6)
    print("[difflinear] forward matches reference + gradcheck PASSED")


def test_block_matches_reference():
    torch.manual_seed(1)
    # The residual stream runs in fp32 (the block promotes via .float()), so the
    # whole block is an fp32 computation; compare against the fp32 reference.
    d, nq, nkv, hd, inter = 16, 4, 2, 8, 32
    entry, meta, refw, lins = _build_block(d, nq, nkv, hd, inter, dtype=torch.float32, r=0)
    net = _headless_net()

    b, t = 2, 5
    hidden = torch.randn(b, t, d, dtype=torch.float32)
    positions = torch.arange(t).unsqueeze(0).expand(b, t)
    attn_bias = net._attn_bias(None, t, hidden.device, torch.float32)

    out = net._block_forward(meta, entry, hidden, positions, attn_bias)
    ref = _ref_block(meta, refw, hidden, positions)
    err = (out - ref).abs().max().item()
    assert err < 1e-4, f"block forward mismatch vs reference: max|Δ|={err}"
    print(f"[block] forward matches plain-torch reference (max|Δ|={err:.2e}) PASSED")


def test_gemma_block_matches_reference():
    # The Gemma/Qwen3 feature path: (1+w) norms, per-head q/k/v norm, alternating
    # sliding window, attn softcap, GeGLU, and sandwich post-norms -- all at once.
    torch.manual_seed(3)
    d, nq, nkv, hd, inter = 16, 4, 2, 8, 32
    feats = {"qk_norm": True, "v_norm": True, "post_norm": True}
    entry, meta, refw, lins = _build_block(
        d, nq, nkv, hd, inter, dtype=torch.float32, r=0,
        qk_norm=True, v_norm=True, post_norm=True,
        activation="gelu", window=3, softcap=50.0, norm_bias=1.0,
        layer_scalar=0.7,
    )
    net = _headless_net()

    b, t = 2, 7
    hidden = torch.randn(b, t, d, dtype=torch.float32)
    positions = torch.arange(t).unsqueeze(0).expand(b, t)
    attn_bias = net._attn_bias(None, t, hidden.device, torch.float32, window=3)

    out = net._block_forward(meta, entry, hidden, positions, attn_bias)
    ref = _ref_block_gemma(meta, refw, hidden, positions, feats)
    err = (out - ref).abs().max().item()
    assert err < 1e-4, f"gemma block forward mismatch vs reference: max|Δ|={err}"
    print(f"[block-gemma] q/k/v-norm + sandwich + GeGLU + sliding + softcap "
          f"matches reference (max|Δ|={err:.2e}) PASSED")


def test_afmoe_block_matches_reference():
    # The AFMoE (Trinity) attention features: a separate full-width output
    # gate (self_attn.gate_proj, sigmoid on the flattened context before
    # o_proj), NoPE (no RoPE at all -- the full-attention layers), q/k norms
    # and sandwich post-norms. The MoE half is covered by test_moe's dots
    # tests; here the block runs a dense MLP (AFMoE's first
    # num_dense_layers), so this also exercises the mixed dense/MoE layout.
    torch.manual_seed(5)
    d, nq, nkv, hd, inter = 16, 4, 2, 8, 32
    feats = {"qk_norm": True, "post_norm": True, "full_gate": True}
    entry, meta, refw, lins = _build_block(
        d, nq, nkv, hd, inter, dtype=torch.float32, r=0,
        qk_norm=True, post_norm=True, full_gate=True, nope=True,
    )
    net = _headless_net()

    b, t = 2, 7
    hidden = torch.randn(b, t, d, dtype=torch.float32)
    positions = torch.arange(t).unsqueeze(0).expand(b, t)
    attn_bias = net._attn_bias(None, t, hidden.device, torch.float32)

    out = net._block_forward(meta, entry, hidden, positions, attn_bias)
    ref = _ref_block_gemma(meta, refw, hidden, positions, feats)
    err = (out - ref).abs().max().item()
    assert err < 1e-4, f"afmoe block forward mismatch vs reference: max|Δ|={err}"

    # Sliding variant: RoPE present, window mask, gate still on.
    entry2, meta2, refw2, _ = _build_block(
        d, nq, nkv, hd, inter, dtype=torch.float32, r=0,
        qk_norm=True, post_norm=True, full_gate=True, window=3,
    )
    bias2 = net._attn_bias(None, t, hidden.device, torch.float32, window=3)
    out2 = net._block_forward(meta2, entry2, hidden, positions, bias2)
    ref2 = _ref_block_gemma(meta2, refw2, hidden, positions, feats)
    err2 = (out2 - ref2).abs().max().item()
    assert err2 < 1e-4, f"afmoe sliding block mismatch vs reference: max|Δ|={err2}"

    # The gate adapter must be trainable: grads flow into g_proj's LoRA.
    entry3, meta3, _, _ = _build_block(
        d, nq, nkv, hd, inter, dtype=torch.float32, r=4,
        full_gate=True, nope=True,
    )
    with torch.no_grad():
        entry3.g_proj.lora_b.copy_(torch.randn_like(entry3.g_proj.lora_b) * 0.1)
    h3 = torch.randn(b, t, d, dtype=torch.float32, requires_grad=True)
    out3 = net._block_forward(meta3, entry3, h3, positions, attn_bias)
    out3.square().mean().backward()
    assert entry3.g_proj.lora_a.grad is not None \
        and entry3.g_proj.lora_a.grad.abs().sum() > 0, \
        "no gradient reached the attention gate adapter"
    print(f"[block-afmoe] full-width output gate + NoPE/sliding + q/k-norm + "
          f"sandwich matches reference (max|Δ|={max(err, err2):.2e}); gate "
          f"adapter receives grad PASSED")


def test_spark_headwise_gate_block_matches_reference():
    # Spark-X2.5 attention: a HEADWISE sigmoid output gate (self_attn.g_proj,
    # [hidden, nq] -> one scalar per q head, broadcast over head_dim before
    # o_proj -- the inference mul_sigmoid_broadcast_ kernel), on plain
    # pre-norm blocks with GeGLU; 3 of 4 layers sliding-window, the rest
    # full attention. Both layer kinds here.
    torch.manual_seed(7)
    d, nq, nkv, hd, inter = 16, 4, 2, 8, 32
    feats = {"headwise_gate": True}
    net = _headless_net()
    b, t = 2, 9
    hidden = torch.randn(b, t, d, dtype=torch.float32)
    positions = torch.arange(t).unsqueeze(0).expand(b, t)

    # Sliding layer (window smaller than t so the band mask is exercised).
    entry, meta, refw, _ = _build_block(
        d, nq, nkv, hd, inter, dtype=torch.float32, r=0,
        activation="gelu", window=4, headwise_gate=True,
    )
    bias = net._attn_bias(None, t, hidden.device, torch.float32, window=4)
    out = net._block_forward(meta, entry, hidden, positions, bias)
    ref = _ref_block_gemma(meta, refw, hidden, positions, feats)
    err = (out - ref).abs().max().item()
    assert err < 1e-4, f"spark sliding block mismatch vs reference: max|Δ|={err}"

    # Full-attention layer.
    entry2, meta2, refw2, _ = _build_block(
        d, nq, nkv, hd, inter, dtype=torch.float32, r=0,
        activation="gelu", headwise_gate=True,
    )
    bias2 = net._attn_bias(None, t, hidden.device, torch.float32)
    out2 = net._block_forward(meta2, entry2, hidden, positions, bias2)
    ref2 = _ref_block_gemma(meta2, refw2, hidden, positions, feats)
    err2 = (out2 - ref2).abs().max().item()
    assert err2 < 1e-4, f"spark full block mismatch vs reference: max|Δ|={err2}"

    # The gate is not a no-op: zeroing its weight (sigmoid(0) = 0.5 per head)
    # must change the output, so a forgotten multiply can't pass by accident.
    with torch.no_grad():
        refw2["g"].zero_()
    out2z = net._block_forward(meta2, entry2, hidden, positions, bias2)
    assert (out2z - out2).abs().max().item() > 1e-3, \
        "headwise gate had no effect on the block output"

    # The gate adapter is trainable when opted in: grads reach g_proj's LoRA.
    entry3, meta3, _, _ = _build_block(
        d, nq, nkv, hd, inter, dtype=torch.float32, r=2,
        activation="gelu", headwise_gate=True,
    )
    with torch.no_grad():
        entry3.g_proj.lora_b.copy_(torch.randn_like(entry3.g_proj.lora_b) * 0.1)
    h3 = torch.randn(b, t, d, dtype=torch.float32, requires_grad=True)
    out3 = net._block_forward(meta3, entry3, h3, positions, bias2)
    out3.square().mean().backward()
    assert entry3.g_proj.lora_a.grad is not None \
        and entry3.g_proj.lora_a.grad.abs().sum() > 0, \
        "no gradient reached the headwise gate adapter"
    print(f"[block-spark] headwise output gate + sliding/full + GeGLU matches "
          f"reference (max|Δ|={max(err, err2):.2e}); gate adapter receives grad PASSED")


def test_block_backward_reaches_adapters_only():
    torch.manual_seed(2)
    d, nq, nkv, hd, inter, r = 16, 4, 2, 8, 32, 4
    entry, meta, refw, lins = _build_block(d, nq, nkv, hd, inter, dtype=torch.float32, r=r)
    net = _headless_net()

    # B inits to zero (no-op adapter), which makes grad_A exactly zero on the
    # first step; give B a nonzero value so grad flow into A is exercised too.
    adapters_all = [entry.q_proj, entry.k_proj, entry.v_proj, entry.o_proj,
                    entry.gates[0], entry.ups[0], entry.downs[0]]
    with torch.no_grad():
        for adp in adapters_all:
            adp.lora_b.copy_(torch.randn_like(adp.lora_b) * 0.1)

    # Snapshot frozen base weights.
    base0 = {k: v.frozen_weight.clone() for k, v in lins.items()}

    b, t, V = 2, 6, 20
    hidden = torch.randn(b, t, d, dtype=torch.float32, requires_grad=True)
    positions = torch.arange(t).unsqueeze(0).expand(b, t)
    attn_bias = net._attn_bias(None, t, hidden.device, torch.float32)

    head = torch.randn(d, V, dtype=torch.float32)        # frozen LM head
    labels = torch.randint(0, V, (b, t))

    out = net._block_forward(meta, entry, hidden, positions, attn_bias)
    loss = fused_linear_cross_entropy(out, lambda: head, labels, chunk=8, shift=True)
    loss.backward()

    # Every adapter must have received a gradient (signal flows through rope,
    # attention, GQA repeat, softmax, SwiGLU and both residual joins).
    adapters = [entry.q_proj, entry.k_proj, entry.v_proj, entry.o_proj,
                entry.gates[0], entry.ups[0], entry.downs[0]]
    for adp in adapters:
        assert adp.lora_a.grad is not None and adp.lora_a.grad.abs().sum() > 0, \
            f"no grad into lora_a of {adp.key}"
        assert adp.lora_b.grad is not None, f"no grad into lora_b of {adp.key}"
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0, "no grad into input"

    # Optimiser step must not touch the frozen base.
    opt = torch.optim.SGD([p for a in adapters for p in (a.lora_a, a.lora_b)], lr=0.1)
    opt.step()
    for k, v in lins.items():
        assert torch.equal(v.frozen_weight, base0[k]), f"frozen base {k} changed!"
    print("[block] backward reaches all adapters, base stays frozen PASSED")


def test_packing_block_isolation():
    # Sample packing: a packed block's per-document outputs must EQUAL running each
    # document alone -- the block-diagonal mask (seg_ids) plus per-document RoPE
    # position reset. This is the eager reference path (the flash-varlen path is
    # GPU-only). A leak here would mean packed training silently mixes documents.
    torch.manual_seed(5)
    d, nq, nkv, hd, inter = 16, 4, 2, 8, 32
    entry, meta, refw, lins = _build_block(d, nq, nkv, hd, inter, dtype=torch.float32, r=0)
    net = _headless_net()

    L0, L1 = 4, 3
    doc0 = torch.randn(1, L0, d, dtype=torch.float32)
    doc1 = torch.randn(1, L1, d, dtype=torch.float32)

    def run_alone(doc):
        t = doc.shape[1]
        pos = torch.arange(t).unsqueeze(0)
        bias = net._attn_bias(None, t, doc.device, torch.float32)
        return net._block_forward(meta, entry, doc, pos, bias)

    ref0, ref1 = run_alone(doc0), run_alone(doc1)

    # Pack the two documents into one sequence: seg ids mark membership, positions
    # reset per document, and the bias is built block-diagonal from seg_ids.
    packed = torch.cat([doc0, doc1], dim=1)                  # [1, L0+L1, d]
    seg = torch.tensor([[0] * L0 + [1] * L1])
    pos = torch.tensor([list(range(L0)) + list(range(L1))])
    bias = net._attn_bias(None, L0 + L1, packed.device, torch.float32, seg_ids=seg)
    out = net._block_forward(meta, entry, packed, pos, bias)

    e0 = (out[:, :L0] - ref0).abs().max().item()
    e1 = (out[:, L0:] - ref1).abs().max().item()
    assert e0 < 1e-5 and e1 < 1e-5, f"packing leak: doc0 max|Δ|={e0}, doc1 max|Δ|={e1}"
    print(f"[packing] packed block == per-document (max|Δ|={max(e0, e1):.2e}) PASSED")


def test_packing_pad_no_nan():
    # Trailing pad positions (attention_mask=0; seg id inherits the last document)
    # must not produce NaNs at real positions: a pad query attends back into its
    # document (never fully masked), and real queries never attend to pad keys.
    torch.manual_seed(6)
    d, nq, nkv, hd, inter = 16, 4, 2, 8, 32
    entry, meta, refw, lins = _build_block(d, nq, nkv, hd, inter, dtype=torch.float32, r=0)
    net = _headless_net()

    L0, L1, pad = 3, 2, 2
    t = L0 + L1 + pad
    hidden = torch.randn(1, t, d, dtype=torch.float32)
    seg = torch.tensor([[0] * L0 + [1] * L1 + [1] * pad])   # pad inherits last doc seg
    am = torch.tensor([[1] * (L0 + L1) + [0] * pad])
    pos = torch.tensor([list(range(L0)) + list(range(L1)) + [0] * pad])
    bias = net._attn_bias(am, t, hidden.device, torch.float32, seg_ids=seg)
    out = net._block_forward(meta, entry, hidden, pos, bias)
    assert torch.isfinite(out[:, :L0 + L1]).all(), "NaN/inf at real positions under packing"
    print("[packing] trailing pads produce no NaN at real positions PASSED")


def test_sliding_window_right_pad_no_nan():
    # DPO/KTO batches right-pad rows of different lengths. On a sliding layer
    # a pad query more than `window` past its row's last real token sees only
    # (masked) pad keys; the bias must not leave that row fully masked, or its
    # NaN poisons the real tokens of the row on the NEXT layer. The padded
    # row's real outputs must equal the same row run unpadded.
    torch.manual_seed(8)
    d, nq, nkv, hd, inter, w = 16, 4, 2, 8, 32, 4
    entry, meta, _, _ = _build_block(d, nq, nkv, hd, inter, dtype=torch.float32,
                                     r=0, activation="gelu", window=w,
                                     headwise_gate=True)
    net = _headless_net()
    t, L = 12, 3                                    # pad gap 9 > window
    am = torch.tensor([[1] * t, [1] * L + [0] * (t - L)])
    pos = (am.cumsum(-1) - 1).clamp_min(0)
    h = torch.randn(2, t, d, dtype=torch.float32)
    bias = net._attn_bias(am, t, h.device, torch.float32, window=w)
    assert not torch.isinf(bias).all(-1).any(), "fully-masked attention row"
    out = net._block_forward(meta, entry, h, pos, bias)
    out = net._block_forward(meta, entry, out, pos, bias)   # second layer
    assert torch.isfinite(out).all(), "NaN/inf after a sliding layer with right-padding"

    bias1 = net._attn_bias(None, L, h.device, torch.float32, window=w)
    ref = net._block_forward(meta, entry, h[1:, :L], pos[1:, :L], bias1)
    ref = net._block_forward(meta, entry, ref, pos[1:, :L], bias1)
    err = (out[1:, :L] - ref).abs().max().item()
    assert err < 1e-5, f"padded row differs from unpadded: max|Δ|={err}"
    print(f"[sliding-pad] right-padding past the window: no NaN, real tokens "
          f"match unpadded (max|Δ|={err:.2e}) PASSED")


def test_modules_to_save_param_groups():
    # Full-trained embed/head (modules_to_save) must be optimized but excluded
    # from weight decay (decaying a whole embedding table is harmful), while LoRA
    # params keep it. Build a headless net and set only the attrs the helpers read.
    net = NativeLlamaQLoRA.__new__(NativeLlamaQLoRA)
    torch.nn.Module.__init__(net)                       # set up _parameters/_buffers
    net._wrappers = []                                  # no LoRA wrappers here
    net.embed_weight = torch.nn.Parameter(torch.zeros(5, 3))
    net.head_weight = torch.nn.Parameter(torch.zeros(3, 5))

    assert net.lora_parameters() == []
    ms = net.modules_to_save_parameters()
    assert ms == [net.embed_weight, net.head_weight]
    assert net.trainable_parameters() == [net.embed_weight, net.head_weight]
    assert net.num_trainable() == 5 * 3 + 3 * 5

    groups = net.param_groups(weight_decay=0.01)
    # group 0 = LoRA (wd kept, here empty); group 1 = embed/head (wd forced to 0).
    assert groups[0]["weight_decay"] == 0.01 and groups[0]["params"] == []
    assert groups[1]["weight_decay"] == 0.0
    assert groups[1]["params"] == [net.embed_weight, net.head_weight]

    # With no modules_to_save, there is no second group at all.
    net.embed_weight = net.head_weight = None
    g = net.param_groups(weight_decay=0.01)
    assert len(g) == 1 and g[0]["weight_decay"] == 0.01
    print("[modules_to_save] param-group split (embed/head = no weight decay) PASSED")


def test_head_logits_vocab_chunked():
    # --head-vocab-chunk: materialized logits are built from head slices (tile
    # rounded to the granularity, ragged tail) and match the single-shot head;
    # without the flag the full head is used and slices are never touched.
    torch.manual_seed(0)
    d, v = 8, 25
    weight = torch.randn(d, v, dtype=torch.float64)
    hidden = torch.randn(2, 5, d, dtype=torch.float64)
    calls = []

    def slice_fn(start, n):
        calls.append((start, n))
        return weight[:, start:start + n]

    net = NativeLlamaQLoRA.__new__(NativeLlamaQLoRA)
    torch.nn.Module.__init__(net)
    net.lm_head_weight_fn = lambda: (lambda: weight)
    net._head_slice = (slice_fn, v, 4)
    for softcap in (0.0, 3.0):
        net.final_softcap = softcap
        ref = hidden @ weight
        if softcap:
            ref = softcap * torch.tanh(ref / softcap)

        calls.clear()
        net.head_vocab_chunk = 10                       # rounds down to 8
        out = net._head_logits(hidden)
        assert calls == [(0, 8), (8, 8), (16, 8), (24, 1)], calls
        assert torch.allclose(out, ref, atol=1e-12)

        calls.clear()
        net.head_vocab_chunk = 0
        assert torch.allclose(net._head_logits(hidden), ref, atol=1e-12)
        assert calls == []
    print("[head] vocab-chunked materialized logits == single-shot head PASSED")


def test_mtp_head_matches_reference_and_trains_head_only():
    # The MTP (multi-token prediction) head forward, Qwen3.5 layout: position i
    # pairs token i's embedding with the trunk's final-norm state at i-1 (zero
    # carry at 0 and at every packed document start), each half RMS-normed by
    # its own pre-fc norm, concatenated [embedding | state], projected by fc
    # (2d -> d), through the head's block and final norm -- vs an independent
    # plain-torch reference. Then: gradients reach every head adapter (fc +
    # the block's projections) while the detached trunk state and the frozen
    # base weights get none, and the trunk/head trainable bookkeeping.
    torch.manual_seed(7)
    d, nq, nkv, hd, inter, V, r = 16, 4, 2, 8, 32, 40, 3
    entry, meta, refw, lins = _build_block(d, nq, nkv, hd, inter,
                                           dtype=torch.float32, r=r)
    fc_lin = MockLinear(2 * d, d, "mtp.fc", dtype=torch.float32)
    fc = DiffLinear(fc_lin, r=r, compute_dtype=torch.float32)
    # Non-zero B so the adapters actually contribute (and are visible in the
    # reference, which reads the effective weights through the wrappers).
    with torch.no_grad():
        for w in [fc, entry.q_proj, entry.k_proj, entry.v_proj, entry.o_proj,
                  entry.gates[0], entry.ups[0], entry.downs[0]]:
            w.lora_b.normal_(std=0.05)

    net = _headless_net()
    nn.Module.__init__(net)          # _parameters/_modules/training for the attrs below
    net.compute_dtype = torch.float32
    net.gradient_checkpointing = False
    net.use_liger = False
    net.head_pre_scale = 1.0
    net._adapters_off = False
    net.embed_weight = None
    net.embed_lora_a = net.embed_lora_b = None
    table = nn.Embedding(V, d)
    table.weight.requires_grad_(False)
    net.embed = types.SimpleNamespace(embedding=table)
    norm_h, norm_e, norm_f = _ns_norm(d, torch.float32), _ns_norm(d, torch.float32), \
        _ns_norm(d, torch.float32)
    net.mtp = types.SimpleNamespace(
        fc=fc, blocks=[entry],
        norm_hidden_spec=_spec(norm_h.weight), norm_embed_spec=_spec(norm_e.weight),
        final_norm_spec=_spec(norm_f.weight))
    net._mtp_block_meta = [meta]
    net._mtp_device = torch.device("cpu")

    b, t = 2, 6
    ids = torch.randint(0, V, (b, t))
    state = torch.randn(b, t, d)                       # the trunk's final-norm output
    positions = torch.arange(t).unsqueeze(0).expand(b, t)
    seg = torch.tensor([[0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 2]])   # row 1: packed docs

    def eff(w):    # effective weight of a wrapper: frozen + scale * A @ B
        return w.linear.frozen_weight + w.scale * (w.lora_a.detach() @ w.lora_b.detach())

    def ref(seg_ids):
        prev = torch.cat([torch.zeros(b, 1, d), state[:, :-1]], dim=1)
        if seg_ids is not None:
            start = torch.ones(b, t, dtype=torch.bool)
            start[:, 1:] = seg_ids[:, 1:] != seg_ids[:, :-1]
            prev = prev.masked_fill(start.unsqueeze(-1), 0.0)
        y = _ref_rmsnorm(prev, norm_h.weight, 1e-5)
        e = _ref_rmsnorm(table.weight[ids], norm_e.weight, 1e-5)
        x = torch.cat([e, y], dim=-1) @ eff(fc)
        rw = dict(refw, q=eff(entry.q_proj), k=eff(entry.k_proj), v=eff(entry.v_proj),
                  o=eff(entry.o_proj), gate=eff(entry.gates[0]),
                  up=eff(entry.ups[0]), down=eff(entry.downs[0]))
        x = _ref_block(meta, rw, x, positions)
        return _ref_rmsnorm(x, norm_f.weight, 1e-5)

    def ctx(seg_ids):
        return {"mem_eff": False, "pack_ctx": None, "attention_mask": None,
                "get_bias": lambda w, dev: net._attn_bias(None, t, dev, torch.float32, w),
                "seg_ids": seg_ids, "trunk_state": state, "position_ids": positions}

    for seg_ids, label in ((None, "unpacked"), (seg, "packed doc starts zero the carry")):
        with torch.no_grad():
            out = net._forward_mtp(ids, ctx(seg_ids))
        err = (out - ref(seg_ids)).abs().max().item()
        assert err < 1e-4, f"MTP forward mismatch vs reference ({label}): max|d|={err}"
        print(f"[mtp] {label}: matches plain-torch reference (max|d|={err:.2e})")
    # The zeroed carry must actually matter (else the packed case tests nothing).
    with torch.no_grad():
        assert not torch.allclose(net._forward_mtp(ids, ctx(None)),
                                  net._forward_mtp(ids, ctx(seg)))

    # Backward: every head adapter gets a gradient; the frozen bases and the
    # (detached) trunk state get none -- the frozen-trunk stage-2 contract.
    net.train()
    out = net._forward_mtp(ids, ctx(None))
    out.float().pow(2).mean().backward()
    wrappers = [fc, entry.q_proj, entry.k_proj, entry.v_proj, entry.o_proj,
                entry.gates[0], entry.ups[0], entry.downs[0]]
    for w in wrappers:
        assert w.lora_a.grad is not None and w.lora_b.grad is not None, w.linear.key
        assert w.lora_b.grad.abs().sum() > 0, f"zero grad on {w.linear.key}"
        assert w.linear.frozen_weight.grad is None
    assert state.grad is None and table.weight.grad is None
    print("[mtp] backward reaches fc + every block adapter; trunk state / base frozen")

    # trunk_trainable / parameter accessors under freeze_trunk semantics.
    trunk_w = DiffLinear(MockLinear(d, d, "model.layers.0.self_attn.q_proj",
                                    dtype=torch.float32), r=r, compute_dtype=torch.float32)
    net._wrappers = [trunk_w] + wrappers
    net._mtp_wrappers = wrappers
    net.head_weight = None
    net.head_lora_a = net.head_lora_b = None
    assert net.trunk_trainable()
    assert len(net.lora_parameters()) == 2 * (1 + len(wrappers))
    trunk_w.lora_a.requires_grad_(False)
    trunk_w.lora_b.requires_grad_(False)
    assert not net.trunk_trainable()
    assert len(net.lora_parameters()) == 2 * len(wrappers)
    assert net.lora_param_groups(0.0)[0]["params"] == net.lora_parameters()
    assert net.mtp_parameters() == net.lora_parameters()
    print("[mtp] freeze_trunk: trunk adapters drop out of the trainable set, head stays")


def test_lr_groups_param_groups():
    # --lr-groups: adapted wrappers matched by module substring / regex / block
    # index / attention kind leave group 0 for a group at their own LR; first
    # match wins; the spec parser accepts JSON and the compact NAME:LR:SEL form.
    parse = _nl.parse_lr_group_specs
    resolve = _nl.resolve_lr_groups
    d, r = 8, 2
    wrappers, meta = [], []
    for bi in range(6):
        meta.append({"sliding_window": -1 if bi % 3 == 2 else 65})   # blocks 2, 5 global
        for leaf in ("self_attn.q_proj", "mlp.down_proj"):
            w = DiffLinear(MockLinear(d, d, f"model.language_model.layers.{bi}.{leaf}",
                                      dtype=torch.float32), r=r, compute_dtype=torch.float32)
            w.block_index = bi
            wrappers.append(w)

    specs = parse(['{"name": "global_attn", "lr": 1e-5, "layers": ["global_attention"]}',
                   "mlp_lo:x0.5:down_proj",
                   "early:2e-4:L0-1"])
    assert specs[0] == {"name": "global_attn", "lr": 1e-5, "layers": ["global_attention"]}
    assert specs[1] == {"name": "mlp_lo", "lr_mul": 0.5, "modules": ["down_proj"]}
    assert specs[2] == {"name": "early", "lr": 2e-4, "layers": ["0-1"]}
    default, groups = resolve(wrappers, meta, specs, base_lr=4e-5, weight_decay=0.01)
    by_name = {g["name"]: g for g in groups}
    assert by_name["global_attn"]["lr"] == 1e-5 and by_name["mlp_lo"]["lr"] == 2e-5
    # blocks 2 and 5 (both linears) -> global_attn; remaining down_projs -> mlp_lo;
    # q_proj of blocks 0, 1 -> early; q_proj of blocks 3, 4 -> default.
    assert len(by_name["global_attn"]["params"]) == 2 * 2 * 2
    assert len(by_name["mlp_lo"]["params"]) == 4 * 2
    assert len(by_name["early"]["params"]) == 2 * 2
    assert len(default) == 2 * 2
    assert all(g["weight_decay"] == 0.01 for g in groups)
    # Dotted substrings are literal: "layers.1." must not catch layer 10+.
    w10 = DiffLinear(MockLinear(d, d, "model.layers.10.self_attn.q_proj", dtype=torch.float32),
                     r=r, compute_dtype=torch.float32)
    w10.block_index = 10
    w1 = wrappers[2]
    dflt, grp = resolve([w1, w10], meta + [{}] * 5,
                        [{"name": "l1", "lr": 1e-6, "modules": ["layers.1."]}], 4e-5, 0.0)
    assert grp[0]["params"] == [w1.lora_a, w1.lora_b] and dflt == [w10.lora_a, w10.lora_b]
    # Regex selector, AND across modules + layers, and a group matching nothing errors.
    _, grp = resolve(wrappers, meta, [{"name": "re", "lr": 1.0,
                                       "modules": [r"re:layers\.[01]\.mlp"], "layers": [1]}],
                     4e-5, 0.0)
    assert len(grp[0]["params"]) == 2
    for bad in ([{"name": "typo", "lr": 1e-5, "modules": ["layers.99."]}],
                [{"name": "nolr", "modules": ["q_proj"]}],
                [{"name": "both", "lr": 1.0, "lr_mul": 1.0, "modules": ["q_proj"]}]):
        try:
            resolve(wrappers, meta, bad, 4e-5, 0.0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")

    # Through the net: param_groups keeps group 0 first, then the named groups,
    # then the (no weight decay) token-row group; the optimizer takes them.
    net = NativeLlamaQLoRA.__new__(NativeLlamaQLoRA)
    nn.Module.__init__(net)
    net._wrappers = wrappers
    net._block_meta = meta
    net.embed_weight = net.head_weight = None
    net.token_rows = nn.Parameter(torch.zeros(3, d))
    net.head_token_rows = net.token_rows          # tied: listed once
    groups = net.param_groups(0.01, base_lr=4e-5, lr_groups=specs[:1], trainable_tokens_lr=1e-3)
    assert [g.get("name") for g in groups] == [None, "global_attn", "trainable_tokens"]
    assert groups[2]["params"] == [net.token_rows] and groups[2]["lr"] == 1e-3 \
        and groups[2]["weight_decay"] == 0.0
    assert sum(len(g["params"]) for g in groups) == 2 * len(wrappers) + 1
    opt = torch.optim.AdamW(groups, lr=4e-5)
    assert [g["lr"] for g in opt.param_groups] == [4e-5, 1e-5, 1e-3]
    assert _nl.describe_lr_groups(specs).startswith("global_attn=1.00e-05[global_attention]")
    print("[lr_groups] module/layer/attention-kind selection, parsing, param groups PASSED")


def test_trainable_token_rows_embed_and_head():
    # --trainable-tokens: the embedding positions whose token is in the set take
    # the trained row (through the module's multiplier); the frozen table gets
    # no gradient, the rows do, and a batch without any trained token still
    # keeps the rows on the graph. On the head side (tied), the logits of the
    # trained tokens come from the same rows -- against a plain-torch
    # reference with those head columns replaced.
    torch.manual_seed(3)
    V, d, n = 20, 6, 3
    table = nn.Embedding(V, d)
    table.weight.requires_grad_(False)
    ids_trained = torch.tensor([4, 9, 17])
    rows = nn.Parameter(torch.randn(n, d))
    net = _headless_net()
    nn.Module.__init__(net)
    net.compute_dtype = torch.float32
    net._adapters_off = False
    net.embed_weight = None
    net.embed_lora_a = net.embed_lora_b = None
    net.embed = types.SimpleNamespace(embedding=table, multiplier=2.0, normalize=False)
    net.token_ids = ids_trained
    net.token_rows = rows
    rmap = torch.full((V,), -1, dtype=torch.long)
    rmap[ids_trained] = torch.arange(n)
    net._token_row_map = rmap
    net._token_init_rows = rows.detach().clone()

    ids = torch.tensor([[1, 4, 9, 2], [17, 17, 3, 0]])
    out = net._embed(ids, torch.device("cpu"))
    ref = 2.0 * table.weight[ids]
    for b in range(2):
        for t in range(4):
            tok = int(ids[b, t])
            if tok in ids_trained.tolist():
                ref[b, t] = 2.0 * rows[rmap[tok]]
    assert torch.allclose(out, ref, atol=1e-6)
    out.pow(2).sum().backward()
    assert rows.grad is not None and rows.grad.abs().sum() > 0
    assert rows.grad[rmap[17]].abs().sum() > 0 and table.weight.grad is None
    rows.grad = None
    # No trained token in the batch: finite, exact frozen lookup, rows still on the graph.
    out2 = net._embed(torch.tensor([[1, 2, 3]]), torch.device("cpu"))
    assert torch.allclose(out2, 2.0 * table.weight[torch.tensor([[1, 2, 3]])])
    assert out2.requires_grad
    # Adapter disabled -> pure frozen path.
    net._adapters_off = True
    assert torch.allclose(net._embed(ids, torch.device("cpu")), 2.0 * table.weight[ids])
    net._adapters_off = False
    # Stats: untouched rows read cos 1 / move 0 / norm 1.
    st = net.trainable_token_stats()
    assert [s["token_id"] for s in st] == [4, 9, 17]
    assert all(abs(s["cos_to_init"] - 1) < 1e-6 and s["rel_move"] < 1e-6 for s in st)

    # Head: tied rows replace the head columns of the trained tokens.
    W = torch.randn(d, V) * 0.3                        # frozen head [hidden, vocab]
    net.train_head = net.lora_head = False
    net.final_softcap = 0.0
    net.head_vocab_chunk = 0
    net._head_slice = None
    net._head_device = torch.device("cpu")
    net.lm_head_weight_fn = lambda: (lambda: W.clone())
    net.head_token_rows = rows
    hidden = torch.randn(2, 5, d, requires_grad=True)
    labels = torch.tensor([[-100, 4, 7, 9, 1], [-100, -100, 17, 2, 3]])
    loss = net._head_loss(hidden, labels)
    W_ref = W.clone()
    W_ref[:, ids_trained] = rows.detach().t()
    logits = hidden[:, :-1].reshape(-1, d) @ W_ref
    lbl = labels[:, 1:].reshape(-1)
    ref_loss = F.cross_entropy(logits[lbl != -100], lbl[lbl != -100])
    assert torch.allclose(loss, ref_loss, atol=1e-6), (loss.item(), ref_loss.item())
    loss.backward()
    assert rows.grad is not None and rows.grad.abs().sum() > 0 and hidden.grad is not None
    # Softcap applies after the column swap (Gemma).
    net.final_softcap = 30.0
    loss_c = net._head_loss(hidden.detach(), labels)
    ref_c = F.cross_entropy((30.0 * torch.tanh(logits / 30.0))[lbl != -100], lbl[lbl != -100])
    assert torch.allclose(loss_c, ref_c, atol=1e-6)
    print("[trainable_tokens] embed row swap + tied head columns match reference, "
          "rows get gradient, table frozen PASSED")


def test_rows_only_adapter_resume():
    # Stage 1 of the trained-token-rows recipe saves an adapter with NO
    # per-linear tensors (targets []): no adapter_model.safetensors, just the
    # rows sidecar. Stage 2 resumes it into a run WITH targets (default or
    # pissa init): the rows come back, the fresh wrappers keep their init, and
    # a checkpoint that names targets but lacks the tensors still fails.
    import json, tempfile, shutil
    from safetensors.torch import load_file
    torch.manual_seed(5)
    d, r = 6, 4

    def rows_net(wrappers, init_lora="default"):
        net = _headless_net()
        nn.Module.__init__(net)
        net._wrappers = wrappers
        net.r, net.lora_alpha, net.use_rslora = r, float(r), False
        net.init_lora = init_lora
        net.embed_weight = net.head_weight = None
        net.embed_lora_a = net.head_lora_a = None
        net.lora_embed = net.lora_head = False
        net.tie_word_embeddings = True
        net.token_ids = torch.tensor([4, 9, 17])
        net.token_rows = nn.Parameter(torch.randn(3, d))
        net.head_token_rows = net.token_rows
        net.trainable_tokens_head = "tied"
        net.embed = types.SimpleNamespace(multiplier=2.0, normalize=False)
        return net

    def wrapper(pissa=False):
        dl = DiffLinear(MockLinear(8, 8, key="model.layers.0.self_attn.q_proj",
                                   dtype=torch.float32),
                        r=r, alpha=float(r), compute_dtype=torch.float32)
        if pissa:
            dl.set_init_offset(torch.randn(8, r), torch.randn(r, 8))
        return dl

    stage1 = rows_net([])
    td = tempfile.mkdtemp()
    try:
        stage1.save_adapter(td)
        assert not os.path.exists(os.path.join(td, "adapter_model.safetensors"))
        cfg = json.load(open(os.path.join(td, "adapter_config.json")))
        assert cfg["target_modules"] == [] and cfg["trainable_tokens"] == [4, 9, 17]
        assert cfg["trainable_tokens_embed_scale"] == 2.0
        # The signal the trainer's dataset check shares with load_adapter.
        assert _nl.adapter_has_no_linear(td)
        assert not _nl.adapter_has_no_linear(os.path.join(td, "missing"))

        # Stage 2, default init: 0 per-linear adapters resumed, B still zero.
        dl = wrapper()
        a_init = dl.lora_a.detach().clone()
        net2 = rows_net([dl])
        assert net2.load_adapter(td) == 0
        assert torch.equal(net2.token_rows, stage1.token_rows)
        assert torch.equal(dl.lora_a, a_init) and dl.lora_b.abs().max() == 0

        # Stage 2, pissa init: the offsets this run computed are kept.
        dl = wrapper(pissa=True)
        a0 = dl.init_a0.clone()
        net3 = rows_net([dl], init_lora="pissa")
        assert net3.load_adapter(td) == 0
        assert net3.init_lora == "pissa" and torch.equal(dl.init_a0, a0)
        assert torch.equal(net3.token_rows, stage1.token_rows)

        # A run without trainable tokens has nothing to take from this dir.
        net4 = rows_net([wrapper()])
        net4.token_rows = net4.head_token_rows = None
        try:
            net4.load_adapter(td)
        except ValueError:
            pass
        else:
            raise AssertionError("rows-only dir resumed into a run without rows")

        # The config naming targets whose tensors are missing is still an error.
        cfg["target_modules"] = ["q_proj"]
        json.dump(cfg, open(os.path.join(td, "adapter_config.json"), "w"))
        assert not _nl.adapter_has_no_linear(td)
        try:
            rows_net([wrapper()]).load_adapter(td)
        except KeyError:
            pass
        else:
            raise AssertionError("missing per-linear tensors did not raise")
    finally:
        shutil.rmtree(td)
    print("[trainable_tokens] rows-only adapter resumes into default/pissa stage 2 PASSED")


def test_difflinear_lora_dropout_active_and_ste_refused():
    """R2-02: DiffLinear.lora_drop must not be shadowed by a class attribute;
    dropout must be active in train mode, leave base undropped, and be refused
    by quant_aware=ste."""
    import pytest
    torch.manual_seed(20)
    lin = MockLinear(32, 24, key="model.layers.0.self_attn.q_proj", dtype=torch.float64)
    dl = DiffLinear(lin, r=4, alpha=8.0, compute_dtype=torch.float64, dropout=0.5)
    assert dl.lora_drop is not None and isinstance(dl.lora_drop, nn.Dropout)
    assert dl.lora_drop.p == 0.5

    dl.train()
    x = torch.randn(16, 32, dtype=torch.float64)
    # B == 0: base path must be completely undropped.
    assert torch.allclose(dl(x), x @ lin.inner._w, atol=1e-10)

    # Nonzero B: train mode dropout must vary outputs; eval mode must be deterministic.
    with torch.no_grad():
        dl.lora_b.normal_(0, 0.5)
    y1 = dl(x)
    y2 = dl(x)
    assert not torch.allclose(y1, y2), "DiffLinear lora_dropout had no effect in train mode"
    dl.eval()
    expected = x @ lin.inner._w + dl.scale * ((x @ dl.lora_a.double()) @ dl.lora_b.double())
    assert torch.allclose(dl(x), expected, atol=1e-10)

    # quant_aware=ste must refuse lora_dropout > 0 now that w.lora_drop is visible.
    qa = _load("quant_aware")
    net = _headless_net()
    net._wrappers = [dl]
    with pytest.raises(SystemExit):
        qa.configure_quant_aware(net, "ste", scale=1.0, verbose=False)
    print("[difflinear] R2-02 lora_dropout active + STE refusal PASSED")


def test_difflinear_padded_in_and_trim_padded_out():
    """M07 (training half): DiffLinear must zero-extend narrower inputs and
    trim padded outputs when trim_padded_out=True, for both r > 0 and r == 0."""
    torch.manual_seed(21)
    in_pad, in_real = 128, 96
    out_pad, out_real = 128, 80

    for r in (4, 0):
        lin = MockLinear(in_pad, out_pad, key="model.layers.0.self_attn.o_proj",
                         dtype=torch.float64)
        lin.in_features_unpadded = in_real
        lin.out_features_unpadded = out_real
        lin.trim_padded_out = True
        # Put large noise in the padded output columns and padded input rows to
        # prove neither leaks into trimmed outputs or input gradients.
        with torch.no_grad():
            lin.inner._w[:, out_real:] = 100.0
            lin.inner._w[in_real:, :] = 100.0

        dl = DiffLinear(lin, r=r, alpha=8.0, compute_dtype=torch.float64)
        if r > 0:
            with torch.no_grad():
                dl.lora_b[:, :out_real].normal_(0, 0.2)

        x = torch.randn(2, 5, in_real, dtype=torch.float64, requires_grad=True)
        y = dl(x)
        assert y.shape == (2, 5, out_real), f"expected trimmed shape, got {y.shape}"
        y.pow(2).sum().backward()
        assert x.grad.shape == (2, 5, in_real)

        # Reference on real unpadded slice only
        xr = x.detach().clone().requires_grad_(True)
        yr = xr @ lin.inner._w[:in_real, :out_real]
        if r > 0:
            yr = yr + dl.scale * ((xr @ dl.lora_a[:in_real, :].detach().double())
                                  @ dl.lora_b[:, :out_real].detach().double())
        yr.pow(2).sum().backward()
        assert torch.allclose(y, yr, atol=1e-9), f"r={r} trimmed forward mismatch"
        assert torch.allclose(x.grad, xr.grad, atol=1e-9), f"r={r} trimmed grad_x mismatch"
    print("[difflinear] M07 padded input & trim_padded_out PASSED")


def test_sqrtsp_router_extreme_negative_logits_no_nan():
    """M08: sqrtsp and sqrtsp_hash routers must produce finite gradients even
    when unselected expert logits are extremely negative (softplus underflow)."""
    torch.manual_seed(22)
    d, num_experts, top_k = 8, 6, 2
    for rtype in ("sqrtsp", "sqrtsp_hash"):
        net = _headless_net()
        nn.Module.__init__(net)
        net.compute_dtype = torch.float32
        net._expert_bank_map = {}

        # Craft router weights so experts 2..5 get logits ~ -500 (softplus == 0).
        r_lin = MockLinear(d, num_experts, key="model.layers.0.mlp.gate", dtype=torch.float32)
        with torch.no_grad():
            r_lin.inner._w.zero_()
            r_lin.inner._w[0, 0] = 1.0
            r_lin.inner._w[0, 1] = 0.5
            r_lin.inner._w[0, 2:] = -500.0
        router = DiffLinear(r_lin, r=0, compute_dtype=torch.float32, use_bias=False)

        entry = nn.Module()
        entry.router = router
        entry.expert_gates = nn.ModuleList([
            DiffLinear(MockLinear(d, d, key=f"e{e}.g", dtype=torch.float32),
                       r=2, alpha=4.0, compute_dtype=torch.float32)
            for e in range(num_experts)
        ])
        entry.expert_ups = nn.ModuleList([
            DiffLinear(MockLinear(d, d, key=f"e{e}.u", dtype=torch.float32),
                       r=2, alpha=4.0, compute_dtype=torch.float32)
            for e in range(num_experts)
        ])
        entry.expert_downs = nn.ModuleList([
            DiffLinear(MockLinear(d, d, key=f"e{e}.d", dtype=torch.float32),
                       r=2, alpha=4.0, compute_dtype=torch.float32)
            for e in range(num_experts)
        ])
        entry.gates = nn.ModuleList()
        entry.ups = nn.ModuleList()
        entry.downs = nn.ModuleList()
        entry.shared_gate = None

        meta = {
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "activation": "silu",
            "router_type": rtype,
            "routed_scaling_factor": 1.0,
        }
        input_ids = None
        if rtype == "sqrtsp_hash":
            meta["tid2eid"] = torch.tensor([[0, 1], [0, 1], [1, 0], [0, 1]], dtype=torch.long)
            input_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)

        x = torch.ones(2, 2, d, dtype=torch.float32, requires_grad=True)
        out = net._moe_out(meta, entry, x, input_ids=input_ids)
        out.pow(2).sum().backward()
        assert torch.isfinite(out).all(), f"{rtype} forward nonfinite"
        assert torch.isfinite(x.grad).all(), f"{rtype} backward produced NaN/Inf grad"
    print("[moe] M08 sqrtsp/sqrtsp_hash extreme negative logits no NaN PASSED")


def test_head_loss_fp16_lora_head_and_token_rows_no_underflow():
    """M21: NativeLlamaQLoRA._head_loss with FP16 frozen head + lora_head +
    head_token_rows must not underflow gradients at large V and M."""
    torch.manual_seed(23)
    b, t, d, v, r = 8, 129, 16, 4096, 4
    w_fp16 = (torch.randn(d, v, dtype=torch.float32) * 0.05).to(torch.float16)

    net = _headless_net()
    nn.Module.__init__(net)
    net.train_head = False
    net.lora_head = True
    net.final_softcap = 0.0
    net._adapters_off = False
    net._module_lora_scale = 0.5
    net.lm_head = MockLinear(d, v, key="lm_head", dtype=torch.float16)
    net.lm_head.inner._w = w_fp16
    net.head_lora_a = nn.Parameter(torch.randn(d, r, dtype=torch.float32) * 0.1)
    net.head_lora_b = nn.Parameter(torch.randn(r, v, dtype=torch.float32) * 0.1)
    net.token_ids = torch.tensor([3, 123, 2048], dtype=torch.long)
    net.head_token_rows = nn.Parameter(torch.randn(3, d, dtype=torch.float32) * 0.1)

    hidden0 = torch.randn(b, t, d, dtype=torch.float32) * 0.5
    labels = torch.randint(0, v, (b, t))
    labels[:, :5] = -100

    # Through _head_loss (with FP16 frozen head weight)
    h_c = hidden0.clone().requires_grad_(True)
    loss_c = net._head_loss(h_c, labels, chunk=128)
    loss_c.backward()

    # Exact FP32 reference
    h_r = hidden0.clone().requires_grad_(True)
    ha_r = net.head_lora_a.detach().clone().requires_grad_(True)
    hb_r = net.head_lora_b.detach().clone().requires_grad_(True)
    htr_r = net.head_token_rows.detach().clone().requires_grad_(True)
    hs = h_r[:, :-1, :].reshape(-1, d)
    lbl = labels[:, 1:].reshape(-1)
    valid = lbl != -100
    logits_r = hs[valid] @ w_fp16.float() + 0.5 * ((hs[valid] @ ha_r) @ hb_r)
    logits_r = logits_r.index_copy(1, net.token_ids, hs[valid] @ htr_r.t())
    loss_r = F.cross_entropy(logits_r, lbl[valid])
    loss_r.backward()

    assert abs(loss_c.item() - loss_r.item()) < 5e-3
    for name, gc, gr in [
        ("hidden", h_c.grad, h_r.grad),
        ("head_lora_a", net.head_lora_a.grad, ha_r.grad),
        ("head_lora_b", net.head_lora_b.grad, hb_r.grad),
        ("head_token_rows", net.head_token_rows.grad, htr_r.grad),
    ]:
        cos = F.cosine_similarity(gc.flatten(), gr.flatten(), dim=0).item()
        assert cos > 0.999, f"M21 _head_loss {name} underflow: cos={cos}"
    print("[head] M21 _head_loss fp16 lora_head + head_token_rows no underflow PASSED")


def test_grad_guard_nonfinite_skips_and_clears_offload():
    """R2-04: grad_guard catches nonfinite loss, clip_params grads, and
    CPUOffloadOptimizer device/queued host grads, and drains queue on skip."""
    gg = _load("grad_guard")

    p1 = nn.Parameter(torch.ones(4))
    p2 = nn.Parameter(torch.ones(4))
    p1.grad = torch.tensor([1.0, 2.0, 3.0, 4.0])
    p2.grad = torch.tensor([0.5, 0.5, 0.5, 0.5])

    # Healthy grads pass and clip
    ok, gn = gg.clip_grad_norm_if_finite([p1, p2], max_grad_norm=1.0, loss_finite=True)
    assert ok and gn > 1.0 and p1.grad.norm() <= 1.0 + 1e-5

    # Nonfinite loss fails before clipping
    p1.grad = torch.tensor([1.0, 0.0, 0.0, 0.0])
    ok, _ = gg.clip_grad_norm_if_finite([p1], max_grad_norm=1.0, loss_finite=False)
    assert not ok

    # Nonfinite clip_params grad (NaN / Inf) fails cleanly without raising
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        p1.grad = torch.tensor([1.0, bad_val, 0.0, 0.0])
        ok, _ = gg.clip_grad_norm_if_finite([p1], max_grad_norm=1.0)
        assert not ok

    # Mock CPUOffloadOptimizer with queued host grad (offload_gradients=True case)
    class _FakeEvent:
        def __init__(self): self.synced = False
        def synchronize(self): self.synced = True

    class _FakeOffloadOpt:
        def __init__(self, p_dev, p_host):
            self.d_opt = None
            self.param_d2h_map = {p_dev: p_host}
            self.queue = {p_dev: _FakeEvent()}
            self.zeroed = False
        def zero_grad(self, set_to_none=True):
            for p in self.param_d2h_map:
                p.grad = None
            self.zeroed = True

    p_dev = nn.Parameter(torch.ones(4))
    p_dev.grad = None  # freed on GPU, only on host
    p_host = torch.ones(4)
    p_host.grad = torch.tensor([1.0, float("nan"), 0.0, 0.0])
    off = _FakeOffloadOpt(p_dev, p_host)

    p1.grad = torch.tensor([0.5, 0.5, 0.5, 0.5])
    ok, _ = gg.clip_grad_norm_if_finite([p1], max_grad_norm=1.0, offload_opt=off)
    assert not ok, "nonfinite queued offload host grad was not caught"
    ev = off.queue[p_dev]
    assert ev.synced, "queued D2H event was not synchronized before checking host grad"

    gg.clear_offload_grads(off)
    assert len(off.queue) == 0 and off.zeroed, "clear_offload_grads did not clear queue"
    print("[grad_guard] R2-04 nonfinite loss/grad/offload guard PASSED")


def test_lr_groups_scalar_layer_zero():
    """R2-26 / R3-45: scalar `layers: 0` (falsy int) must match ONLY layer 0,
    never all layers, and normalize cleanly before logging."""
    specs = _nl.parse_lr_group_specs(['{"name": "L0", "lr_mul": 0.5, "layers": 0, "modules": "q_proj"}'])
    assert specs == [{"name": "L0", "lr_mul": 0.5, "layers": [0], "modules": ["q_proj"]}]
    assert "L0=x0.5[q_proj,L0]" in _nl.describe_lr_groups(specs)

    w0 = DiffLinear(MockLinear(8, 8, key="model.layers.0.self_attn.q_proj", dtype=torch.float32),
                    r=2, alpha=4.0, compute_dtype=torch.float32)
    w0.block_index = 0
    w1 = DiffLinear(MockLinear(8, 8, key="model.layers.1.self_attn.q_proj", dtype=torch.float32),
                    r=2, alpha=4.0, compute_dtype=torch.float32)
    w1.block_index = 1
    meta = [{"sliding_window": None}, {"sliding_window": None}]
    default_p, groups = _nl.resolve_lr_groups([w0, w1], meta, specs, base_lr=1e-4, weight_decay=0.0)
    assert len(groups) == 1 and len(groups[0]["params"]) == 2
    assert len(default_p) == 2  # w1 stays in default group!
    print("[lr_groups] R2-26 scalar layers: 0 PASSED")


def test_phase4_save_load_and_resume_invariants(tmp_path):
    """R2-17..23, R3-19,23,26,27,53: stale pissa sidecar cleanup on dir reuse,
    fresh MTP head on PiSSA trunk, scale mismatch rejection, optimizer param-name
    manifest remapping on reordered lr_groups, scheduler LR recompute on horizon
    change, and padded-slice optimizer moment scrub."""
    import contextlib, json, random, signal, tempfile, threading
    import pytest

    torch.manual_seed(42)

    def _make_net(r=2, alpha=4.0, use_rslora=False, pissa=False, with_mtp=False, pad_out=False):
        net = _headless_net()
        nn.Module.__init__(net)
        w0 = DiffLinear(MockLinear(8, 12 if pad_out else 8, key="model.layers.0.self_attn.q_proj",
                                   dtype=torch.float32),
                        r=r, alpha=alpha, use_rslora=use_rslora, compute_dtype=torch.float32)
        w1 = DiffLinear(MockLinear(8, 8, key="model.layers.1.self_attn.q_proj",
                                   dtype=torch.float32),
                        r=r, alpha=alpha, use_rslora=use_rslora, compute_dtype=torch.float32)
        if pad_out:
            w0.out_real = 8
            w0.zero_padding_()
        if pissa:
            for w in (w0, w1):
                w.set_init_offset(torch.randn(w.lora_a.shape), torch.randn(w.lora_b.shape))
        wrappers = [w0, w1]
        mtp_wrappers = []
        if with_mtp:
            wm = DiffLinear(MockLinear(8, 8, key="mtp.layers.0.self_attn.q_proj",
                                       dtype=torch.float32),
                            r=r, alpha=alpha, use_rslora=use_rslora, compute_dtype=torch.float32)
            wrappers.append(wm)
            mtp_wrappers.append(wm)
        net._wrappers = wrappers
        net._mtp_wrappers = mtp_wrappers
        net.mtp = types.SimpleNamespace() if with_mtp else None
        net.mtp_target_modules = ["q_proj"] if with_mtp else []
        net.r, net.lora_alpha, net.use_rslora = r, alpha, use_rslora
        net.init_lora = "pissa" if pissa else "default"
        net.embed_weight = net.head_weight = None
        net.embed_lora_a = net.embed_lora_b = None
        net.head_lora_a = net.head_lora_b = None
        net.lora_embed = net.lora_head = False
        net.tie_word_embeddings = True
        net._module_lora_scale = alpha / r
        return net

    # 1. PiSSA -> default reuse removes stale pissa_init.safetensors (R2-20/R3-19)
    d_reuse = tmp_path / "reuse"
    net_p = _make_net(pissa=True)
    net_p.save_adapter(str(d_reuse))
    assert (d_reuse / "pissa_init.safetensors").exists()
    cfg_p = json.loads((d_reuse / "adapter_config.json").read_text())
    assert cfg_p["train_r"] == 2 and cfg_p["train_alpha"] == 4.0 and cfg_p["train_use_rslora"] is False

    # 2. Fresh MTP head on PiSSA trunk saves & reloads cleanly (R2-22/R3-53)
    d_mtp = tmp_path / "pissa_mtp"
    net_mtp = _make_net(pissa=False, with_mtp=True)
    net_mtp.load_adapter(str(d_reuse))  # trunk loads PiSSA; fresh MTP gets zero-product offsets
    assert net_mtp._mtp_wrappers[0].init_a0 is not None
    net_mtp.save_adapter(str(d_mtp))
    net_mtp2 = _make_net(pissa=False, with_mtp=True)
    assert net_mtp2.load_adapter(str(d_mtp)) == 3

    # Now overwrite d_reuse with a default adapter -> stale pissa_init must be gone!
    net_d = _make_net(pissa=False)
    net_d.save_adapter(str(d_reuse))
    assert not (d_reuse / "pissa_init.safetensors").exists()

    # 3. Scale mismatch rejected on load_adapter (R2-17/R3-23)
    net_bad_alpha = _make_net(alpha=16.0)
    with pytest.raises(ValueError, match="scale mismatch"):
        net_bad_alpha.load_adapter(str(d_reuse))
    net_bad_rs = _make_net(use_rslora=True)
    with pytest.raises(ValueError, match="scale mismatch"):
        net_bad_rs.load_adapter(str(d_reuse))

    # Extract pure resume helpers from qlora_train_native.py without importing CUDA exllamav3
    src = open(os.path.join(_ROOT, "training", "qlora_train_native.py")).read()
    lo = src.index("TRAINER_STATE_FILE = ")
    hi = src.index("def turn_end_token(")
    ns = {"os": os, "random": random, "signal": signal, "tempfile": tempfile,
          "threading": threading, "contextlib": contextlib, "torch": torch}
    exec(src[lo:hi], ns)

    # 4. Optimizer param-name manifest remaps reordered groups + scrubs padding (R2-18,23)
    net1 = _make_net(pad_out=True)
    w0, w1 = net1._wrappers
    opt1 = torch.optim.AdamW([
        {"params": [w0.lora_a, w0.lora_b], "lr": 1e-3},
        {"params": [w1.lora_a, w1.lora_b], "lr": 2e-3},
    ])
    for i, p in enumerate((w0.lora_a, w0.lora_b, w1.lora_a, w1.lora_b)):
        p.grad = torch.full_like(p, float(i + 1))
    opt1.step()
    sched1 = torch.optim.lr_scheduler.LambdaLR(opt1, lambda s: max(0.0, 1.0 - s / 10.0))
    for _ in range(10):
        opt1.step()
        sched1.step()  # old horizon reached -> LR is 0.0
    # Inject non-zero moment into w0.lora_b's padded slice [:, 8:] AFTER stepping to verify scrub
    opt1.state[w0.lora_b]["exp_avg"][:, 8:] = 9.0
    assert sched1.get_last_lr()[0] == 0.0
    d_st = tmp_path / "state"
    ns["save_trainer_state"](str(d_st), step=10, opt=opt1, sched=sched1,
                             best_val=1.5, best_val_step=8, ema=1.4, net=net1)

    # Resume with REVERSED group order and EXTENDED horizon (steps=20)
    net2 = _make_net(pad_out=True)
    w0_b, w1_b = net2._wrappers
    opt2 = torch.optim.AdamW([
        {"params": [w1_b.lora_a, w1_b.lora_b], "lr": 2e-3},
        {"params": [w0_b.lora_a, w0_b.lora_b], "lr": 1e-3},
    ])
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: max(0.0, 1.0 - s / 20.0))
    rs = ns["load_trainer_state"](str(d_st))
    ns["restore_optimizer_state"](
        opt2, rs["optimizer"],
        saved_param_names=rs["param_names"],
        current_param_names=ns["_opt_param_names"](opt2, net2),
    )
    ns["restore_scheduler_state"](opt2, sched2, rs["scheduler"], list(sched2.base_lrs))
    ns["restore_training_extras"](rs, net=net2, opt=opt2)

    # Verify w0's moment landed on w0_b (NOT w1_b) and padded slice was scrubbed!
    assert torch.allclose(opt2.state[w1_b.lora_a]["exp_avg"], opt1.state[w1.lora_a]["exp_avg"])
    assert torch.allclose(opt2.state[w0_b.lora_a]["exp_avg"], opt1.state[w0.lora_a]["exp_avg"])
    assert opt2.state[w0_b.lora_b]["exp_avg"][:, 8:].abs().max().item() == 0.0
    # Verify scheduler LR immediately recomputed for step=10 / new horizon=20 -> 0.5 * base_lr!
    assert abs(opt2.param_groups[0]["lr"] - 1e-3) < 1e-9
    assert abs(opt2.param_groups[1]["lr"] - 5e-4) < 1e-9
    print("[phase4] save/load/resume/manifest/horizon/pad-scrub invariants PASSED")


def test_phase6_ddp_bitmap_inkling_head_and_expert_stream():
    """M14, R2-07,08,28,30,31: DDP MoE global usage bitmap, Inkling2 execution
    coords, tied embed/head effective projection in _head_logits, and
    expert_stream multi-reader stream synchronization."""
    import collections, contextlib, importlib.util as _ilu

    # 1. R2-07/08: DDP global per-param usage bitmap leaves globally-unused
    #    experts grad=None while syncing partially-routed experts cleanly.
    ddp_src = open(os.path.join(_ROOT, "training", "qlora_train_native_ddp.py")).read()
    lo = ddp_src.index("def ddp_allreduce_grads(")
    hi = ddp_src.index("def ddp_broadcast_flag(")
    reduced = []
    class _FakeDist:
        class ReduceOp:
            MAX = "MAX"
            SUM = "SUM"
        @staticmethod
        def all_reduce(t, op=None):
            if op == "MAX":
                # Simulate another rank having a grad on param 1 (not param 2!)
                t[1] = 1
            else:
                reduced.append(t.clone())
                t.mul_(2.0)  # pretend sum across 2 ranks
    ns = {"torch": torch, "dist": _FakeDist}
    exec(ddp_src[lo:hi], ns)
    p0 = nn.Parameter(torch.ones(2)); p0.grad = torch.tensor([2.0, 4.0])
    p1 = nn.Parameter(torch.ones(2))  # None on rank 0, active on rank 1
    p2 = nn.Parameter(torch.ones(2))  # None on ALL ranks
    ns["ddp_allreduce_grads"]([p0, p1, p2], world_size=2, device="cpu")
    assert p0.grad is not None and torch.allclose(p0.grad, torch.tensor([2.0, 4.0]))
    assert p1.grad is not None and torch.equal(p1.grad, torch.zeros(2))
    assert p2.grad is None, "globally unused MoE expert must remain grad=None"
    assert len(reduced) == 2

    # 2. R2-28: Inkling2 feature_block_indices uses len(layer_plan), not len(blocks)
    net_ink = _headless_net()
    net_ink.blocks = [None] * 4
    net_ink.layer_plan = [(i % 4, i // 4) for i in range(16)]
    assert net_ink.feature_block_indices((0.25, 0.50, 0.75)) == [3, 7, 11]

    # 3. R2-30 / R2-31: _head_logits honors tied embed_weight, lora_head, and head_token_rows
    torch.manual_seed(0)
    V, d, r = 10, 4, 2
    net_h = _headless_net()
    nn.Module.__init__(net_h)
    net_h._adapters_off = False
    net_h.head_vocab_chunk = 0
    net_h._head_slice = None
    net_h.final_softcap = 0.0
    net_h.train_head = True
    net_h._tied_embed_head = True
    net_h.embed_weight = nn.Parameter(torch.randn(V, d))
    net_h.head_weight = None
    net_h.lora_head = True
    net_h._module_lora_scale = 0.5
    net_h.head_lora_a = nn.Parameter(torch.randn(d, r))
    net_h.head_lora_b = nn.Parameter(torch.randn(r, V))
    net_h.token_ids = torch.tensor([2, 7])
    net_h.head_token_rows = nn.Parameter(torch.randn(2, d))
    h = torch.randn(1, 3, d)
    got = net_h._head_logits(h)
    ref = h @ net_h.embed_weight.t() + 0.5 * ((h @ net_h.head_lora_a) @ net_h.head_lora_b)
    ref = ref.clone()
    ref[..., net_h.token_ids] = h @ net_h.head_token_rows.t()
    assert torch.allclose(got, ref, atol=1e-5)

    # 4. M14: expert_stream waits on ALL reader streams before evicting/refilling a slot
    spec = _ilu.spec_from_file_location(
        "exl3train.expert_stream",
        os.path.join(_ROOT, "exllamav3", "training", "expert_stream.py"))
    es = _ilu.module_from_spec(spec)
    spec.loader.exec_module(es)
    class _FakeStream:
        def __init__(self, sid):
            self.cuda_stream = sid
            self.waited_streams = []
            self.waited_events = []
        def wait_stream(self, other): self.waited_streams.append(other.cuda_stream)
        def wait_event(self, ev): self.waited_events.append(ev)
    class _FakeEvent:
        def record(self, s): pass
    s1, s2, side = _FakeStream(101), _FakeStream(202), _FakeStream(999)
    streamer = es.ExpertStreamer("cpu", slots=2, pin=False)
    streamer.cuda = True
    streamer._side = side
    slot = es._Slot(torch.zeros(4, dtype=torch.int16), _FakeEvent())
    cur_ref = [s1]
    orig_cur = torch.cuda.current_stream
    orig_stream_ctx = torch.cuda.stream
    try:
        torch.cuda.current_stream = lambda dev=None: cur_ref[0]
        torch.cuda.stream = lambda s: contextlib.nullcontext()
        streamer._wait(slot)        # s1 reads slot
        cur_ref[0] = s2
        streamer._wait(slot)        # s2 also reads slot
        assert set(slot.readers) == {101, 202}
        # Now s2 triggers an eviction/fill on slot -> side MUST wait on BOTH s1 and s2!
        lay = es._Layer(0)
        lay.numel = 4
        lay.host = torch.ones(4, dtype=torch.int16)
        streamer._fill(lay, slot)
        assert set(side.waited_streams) == {101, 202}, f"missed reader stream: {side.waited_streams}"
        assert slot.readers == {}, "readers must reset for new slot generation"
    finally:
        torch.cuda.current_stream = orig_cur
        torch.cuda.stream = orig_stream_ctx
    print("[phase6] DDP bitmap, Inkling2 coords, tied/overlay head & expert_stream M14 PASSED")


def main():
    from util import run_timed
    run_timed([
        test_difflinear_matches_reference_and_gradchecks,
        test_block_matches_reference,
        test_gemma_block_matches_reference,
        test_afmoe_block_matches_reference,
        test_spark_headwise_gate_block_matches_reference,
        test_block_backward_reaches_adapters_only,
        test_packing_block_isolation,
        test_packing_pad_no_nan,
        test_sliding_window_right_pad_no_nan,
        test_modules_to_save_param_groups,
        test_head_logits_vocab_chunked,
        test_mtp_head_matches_reference_and_trains_head_only,
        test_lr_groups_param_groups,
        test_trainable_token_rows_embed_and_head,
        test_rows_only_adapter_resume,
        test_difflinear_lora_dropout_active_and_ste_refused,
        test_difflinear_padded_in_and_trim_padded_out,
        test_sqrtsp_router_extreme_negative_logits_no_nan,
        test_head_loss_fp16_lora_head_and_token_rows_no_underflow,
        test_grad_guard_nonfinite_skips_and_clears_offload,
    ], label="native-llama")
    print("\nAll native-Llama differentiable-forward checks passed.")


if __name__ == "__main__":
    main()
