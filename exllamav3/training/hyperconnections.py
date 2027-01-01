"""
Differentiable gated-residual hyper-connections (Qwen3.8-Flash-Next /
``qwen4_exp``) for the native training forward.

On this architecture the residual between decoder blocks is not a ``[b, t, d]``
vector but a stack of ``hc_mult`` (4) parallel fp32 streams ``[b, t, H, d]``:
``ExpandStreams`` broadcasts the token embedding into the streams, every
sublayer site (attention / MLP of every block) reads a MIX of the streams and
writes its output back into each stream with its own gate, and a final
combine-less mixer collapses the stack before the LM head (there is no final
RMSNorm). exllamav3's inference module (``modules/hyperconnections.py``,
``GatedResidual``) runs this through fused CUDA kernels; this module is the
plain-torch, autograd-capable transcription of its ``_mix_ref`` -- the fp32
reference the inference parity tests compare the kernels against -- with no
exllamav3 imports, so the CPU test suite loads it standalone.

Site math (``GatedResidual._mix_ref`` / ``apply_``), all fp32::

    normed = rmsnorm_per_stream(x) * norm_w          # norm_w is (1 + w), [H, d]
    flat   = normed.flatten(H, d)                    # [b, t, H*d]
    t      = silu(flat @ down^T / H)                 # low-rank gate, [b, t, rank]
    w      = sigmoid(t @ up^T)                       # [b, t, H*d]
    mixed  = mean_over_streams(w * normed)           # the sublayer's input, [b, t, d]
    post   = 2 * sigmoid(flat @ inject^T / H)        # per-stream inject gate, [b, t, H]
    x'     = x + post[..., None] * y[..., None, :]   # y = sublayer output

The final mixer is the same ``mixed`` with no ``inject`` (``post`` None).
Inference feeds the sublayer ``mixed`` cast to half and keeps the stack fp32;
the training forward casts ``mixed`` to the compute dtype and keeps the stack
fp32 likewise (see ``native_llama._site_in`` / ``_site_out``).
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F


def expand_streams(hidden: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """``ExpandStreams``: broadcast ``[b, t, d]`` into the fp32 stream stack
    ``[b, t, hc_mult, d]`` (a real copy, like the inference module's
    ``.contiguous()``, so later residual adds don't alias the embedding)."""
    return hidden.float().unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()


def gated_residual_mix(streams: torch.Tensor, spec: dict):
    """One site's mix: ``[b, t, H, d]`` fp32 streams -> ``(post, mixed)`` where
    ``mixed`` is ``[b, t, d]`` fp32 (the sublayer input) and ``post`` is the
    ``[b, t, H]`` fp32 inject gate, or ``None`` for the final mixer (no
    ``inject`` in ``spec``). ``spec`` comes from ``backbone.gated_residual_spec``:
    ``hc_mult``, ``eps``, ``norm_w`` ``[H, d]`` (already ``1 + w``), ``down``
    ``[rank, H*d]``, ``up`` ``[H*d, rank]``, ``inject`` ``[H, H*d]`` or None.
    Transcribes ``GatedResidual._mix_ref`` op for op (the matmuls promote the
    fp16 tables to fp32 as the reference does)."""
    H = spec["hc_mult"]
    d = streams.shape[-1]
    # fp64 inputs (gradcheck) stay fp64; everything else runs fp32 like inference.
    x = streams if streams.dtype == torch.float64 else streams.float()
    norm_w = spec["norm_w"].to(x.dtype)
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + spec["eps"]) * norm_w
    flat = normed.flatten(-2)                                             # [b, t, H*d]
    t = F.silu(F.linear(flat, spec["down"].to(x.dtype)) / H)              # [b, t, rank]
    w = torch.sigmoid(F.linear(t, spec["up"].to(x.dtype)))                # [b, t, H*d]
    mixed = (w.unflatten(-1, (H, d)) * normed).mean(dim=-2)               # [b, t, d]
    inject = spec.get("inject")
    post = None
    if inject is not None:
        post = 2.0 * torch.sigmoid(F.linear(flat, inject.to(x.dtype)) / H)   # [b, t, H]
    return post, mixed


def gated_residual_apply(streams: torch.Tensor, y: torch.Tensor,
                         post: torch.Tensor) -> torch.Tensor:
    """The site's residual update ``x + post (x) y`` (``GatedResidual.apply_``,
    out of place): every stream ``h`` receives ``post[..., h] * y``. ``y`` is
    the sublayer output in the compute dtype; promoted to the stack's dtype
    exactly as the inference ``y.float()`` does."""
    return streams + post.unsqueeze(-1) * y.to(streams.dtype).unsqueeze(-2)


def streams_mean(streams: torch.Tensor) -> torch.Tensor:
    """The collapsed hidden state the inference block EXPORTS for a stream-stack
    residual (``TransformerBlock.forward``: ``x.mean(dim=2)``) -- what the
    EBFT feature taps read on this architecture."""
    return streams.mean(dim=2)


# ---------------------------------------------------------------------------
# mHC (manifold-constrained hyper-connections): DeepSeek-V4 / GLM-5.3-Flash.
# ---------------------------------------------------------------------------
# A different hyper-connection kind from the GatedResidual above (same stream
# stack ``[b, t, H, d]`` fp32, different site math). exllamav3's inference
# module is ``modules/hyperconnections.py`` ``HyperConnection`` (fused
# ``ext.hc_mix`` / ``ext.hc_apply`` kernels with a torch fallback,
# ``_mix_unfused`` / ``apply_``) and ``HyperHead``; the functions below are
# the plain-torch, autograd-capable transcription of those fallbacks, which
# follow the transformers reference (``DeepseekV4HyperConnection``) op for op.
#
# Site math (``HyperConnection._mix_unfused`` / ``apply_``), all fp32::
#
#     flat   = rmsnorm_unweighted(x.flatten(H, d))           # [b, t, H*d]
#     mix    = flat @ fn^T                                    # [b, t, 2H + H*H]
#     pre_w, post_w, comb_w = split(mix, [H, H, H*H])
#     pre    = sigmoid(pre_w * scale[0] + base[:H]) + hc_eps  # [b, t, H]
#     post   = 2 * sigmoid(post_w * scale[1] + base[H:2H])    # [b, t, H]
#     comb   = softmax(comb_w.view(H, H) * scale[2] + base[2H:].view(H, H), -1) + hc_eps
#     comb   = comb / (comb.sum(-2) + hc_eps)                 # columns
#     repeat sinkhorn_iters - 1 times:
#         comb = comb / (comb.sum(-1) + hc_eps)               # rows
#         comb = comb / (comb.sum(-2) + hc_eps)               # columns
#     collapsed = sum_k pre[..., k] * x[..., k, :]            # the sublayer input, [b, t, d]
#     x'     = post[..., None] * y[..., None, :] + comb^T @ x  # y = sublayer output
#
# The block's own pre-norm (input_layernorm / post_attention_layernorm) then
# runs on ``collapsed`` (inference: ``mix_norm``; folded into the kernel when
# it can be, else the module's ``forward`` on the half collapsed rows). The
# final ``HyperHead`` collapses the stack with its own ``pre`` gate (DeepSeek-
# V4: ``hc_head_fn/base/scale``) or, on GLM-5.3-Flash, an unweighted mean,
# and the model's final RMSNorm follows.


def _unweighted_rmsnorm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def mhc_mix(streams: torch.Tensor, spec: dict):
    """One mHC site's mix: fp32 ``[b, t, H, d]`` streams -> ``(post, comb,
    collapsed)`` with ``post`` ``[b, t, H]``, ``comb`` ``[b, t, H, H]`` (the
    Sinkhorn-normalized combine matrix) and ``collapsed`` ``[b, t, d]`` (the
    sublayer's input BEFORE the block's pre-norm). ``spec`` comes from
    ``backbone.mhc_spec``: ``hc_mult``, ``eps`` (the unweighted norm's), ``hc_eps``,
    ``sinkhorn_iters``, ``fn`` ``[2H + H*H, H*d]``, ``base`` ``[2H + H*H]``,
    ``scale`` ``[3]`` (all fp32). Transcribes ``HyperConnection._mix_unfused``."""
    H = spec["hc_mult"]
    x = streams if streams.dtype == torch.float64 else streams.float()
    dt = x.dtype
    fn, base, scale = spec["fn"].to(dt), spec["base"].to(dt), spec["scale"].to(dt)
    eps = spec["hc_eps"]
    flat = _unweighted_rmsnorm(x.flatten(2), spec["eps"])            # [b, t, H*d]
    mix = F.linear(flat, fn)                                          # [b, t, 2H + H*H]
    pre_w, post_w, comb_w = mix.split([H, H, H * H], dim=-1)
    pre_b, post_b, comb_b = base.split([H, H, H * H])
    pre_s, post_s, comb_s = scale.unbind(0)
    pre = torch.sigmoid(pre_w * pre_s + pre_b) + eps                  # [b, t, H]
    post = 2.0 * torch.sigmoid(post_w * post_s + post_b)              # [b, t, H]
    comb = comb_w.view(*comb_w.shape[:-1], H, H) * comb_s + comb_b.view(H, H)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(int(spec["sinkhorn_iters"]) - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    collapsed = (pre.unsqueeze(-1) * x).sum(dim=2)                    # [b, t, d]
    return post, comb, collapsed


def mhc_apply(streams: torch.Tensor, y: torch.Tensor, post: torch.Tensor,
              comb: torch.Tensor) -> torch.Tensor:
    """The site's residual update ``x' = post (x) y + comb^T x``
    (``HyperConnection.apply_``'s torch fallback, out of place): stream ``k``
    receives ``post[..., k] * y + sum_j comb[..., j, k] * x[..., j, :]``. ``y``
    is the sublayer output in the compute dtype, promoted to the stack's."""
    yk = y.to(streams.dtype)
    return post.unsqueeze(-1) * yk.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), streams)


def mhc_head(streams: torch.Tensor, spec: dict) -> torch.Tensor:
    """The final ``HyperHead`` collapse ``[b, t, H, d]`` -> ``[b, t, d]`` fp32:
    an unweighted mean over the streams (``spec["mean"]``: GLM-5.3-Flash) or
    the DeepSeek-V4 gate ``sum_k (sigmoid(flat @ fn^T * scale + base) + hc_eps)_k
    * x_k`` with ``fn`` ``[H, H*d]``, ``base`` ``[H]``, ``scale`` ``[1]``
    (``HyperHead.forward``'s torch fallback)."""
    x = streams if streams.dtype == torch.float64 else streams.float()
    if spec.get("mean", False):
        return x.mean(dim=2)
    dt = x.dtype
    flat = _unweighted_rmsnorm(x.flatten(2), spec["eps"])
    mixes = F.linear(flat, spec["fn"].to(dt))                         # [b, t, H]
    pre = torch.sigmoid(mixes * spec["scale"].to(dt) + spec["base"].to(dt)) + spec["hc_eps"]
    return (pre.unsqueeze(-1) * x).sum(dim=2)


# --- Wide Residual (NemoChonk) ---------------------------------------------
#
# Static-weight streams: no input-dependent gate anywhere. A site READS a
# fixed convex-ish mix of the streams (the block's ordinary pre-norm then runs
# on the collapsed row) and WRITES the sublayer output back into each stream
# with a fixed gain after a fixed per-stream retention:
#
#     y        = sum_s alpha[s] * x[:, :, s]            alpha = sigmoid(read_logit)
#     x'[s]    = gamma[s] * x[s] + w[s] * out           w     = 2 * sigmoid(write_logit)
#                                                       gamma = 1 - max_forget * sigmoid(-retention_logit)
#
# (``modules/hyperconnections.py`` ``WideResidual.mix_norm`` / ``apply_``; the
# spec carries the module's own precomputed alpha / w / gamma.) A write-less
# reader is the final readout and the shortcut-MoE input.

class _WideReadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: torch.Tensor):
        # x: [b, t, H, d] fp32/fp64, alpha: [H] frozen -> [b, t, d]
        ctx.alpha = alpha
        H = x.shape[2]
        y = x[:, :, 0] * alpha[0]
        for s in range(1, H):
            y.add_(x[:, :, s], alpha=float(alpha[s]))
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        alpha = ctx.alpha
        H = alpha.numel()
        dx = torch.empty(
            (grad_y.shape[0], grad_y.shape[1], H, grad_y.shape[2]),
            device=grad_y.device, dtype=grad_y.dtype,
        )
        for s in range(H):
            torch.mul(grad_y, alpha[s], out=dx[:, :, s])
        return dx, None


class _WideWriteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, out: torch.Tensor, gamma: torch.Tensor, w: torch.Tensor):
        # x: [b, t, H, d] fp32/fp64, out: [b, t, d], gamma/w: [H] frozen -> [b, t, H, d]
        ctx.gamma = gamma
        ctx.w = w
        ctx.out_dtype = out.dtype
        H = x.shape[2]
        y = torch.empty_like(x)
        out_f = out.to(x.dtype)
        for s in range(H):
            torch.mul(x[:, :, s], gamma[s], out=y[:, :, s])
            y[:, :, s].add_(out_f, alpha=float(w[s]))
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        gamma, w = ctx.gamma, ctx.w
        H = grad_y.shape[2]
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(grad_y)
            for s in range(H):
                torch.mul(grad_y[:, :, s], gamma[s], out=dx[:, :, s])
        dout = None
        if ctx.needs_input_grad[1]:
            acc = grad_y[:, :, 0] * w[0]
            for s in range(1, H):
                acc.add_(grad_y[:, :, s], alpha=float(w[s]))
            dout = acc.to(ctx.out_dtype)
        return dx, dout, None, None


def wide_read(streams: torch.Tensor, spec: dict) -> torch.Tensor:
    """``[b, t, H, d]`` streams -> the ``[b, t, d]`` read, fp32 (fp64 kept
    for gradcheck)."""
    x = streams if streams.dtype == torch.float64 else streams.float()
    alpha = spec["alpha"].to(device=x.device, dtype=x.dtype).view(-1)
    return _WideReadFn.apply(x, alpha)


def wide_write(streams: torch.Tensor, out: torch.Tensor, spec: dict) -> torch.Tensor:
    """The site's residual update for the sublayer output ``out`` ``[b, t,
    d]``: per-stream retention, then the gained write. Out of place."""
    x = streams if streams.dtype == torch.float64 else streams.float()
    gamma = spec["gamma"].to(device=x.device, dtype=x.dtype).view(-1)
    w = spec["w"].to(device=x.device, dtype=x.dtype).view(-1)
    return _WideWriteFn.apply(x, out, gamma, w)


# --- identity HyperConnection (Hy4 Flash) ----------------------------------
#
# The comb-less ``HyperConnection``: no Sinkhorn combine matrix. A site's own
# pre gate collapses the stack for the sublayer and its post gate writes the
# sublayer output back into every stream; the streams never mix with each
# other. Transcribes the torch branch of ``HyperConnection._mix_identity`` and
# the ``comb is None`` branch of ``apply_``. (After the port in Marcoen
# Hirschberg's Hy4 Flash patch.)

def identity_hc_mix(streams: torch.Tensor, spec: dict):
    """``[b, t, H, d]`` fp32 streams -> ``(post [b, t, H], collapsed [b, t,
    d])``, both fp32 (fp64 kept for gradcheck). ``collapsed`` is the sublayer
    input before the block's pre-norm. ``spec``: ``backbone.identity_hc_spec``."""
    H = spec["hc_mult"]
    x = streams if streams.dtype == torch.float64 else streams.float()
    dt = x.dtype
    fn, base, scale = spec["fn"].to(dt), spec["base"].to(dt), spec["scale"].to(dt)
    flat = x.flatten(2)                                               # [b, t, H*d]
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + spec["eps"])
    mix = F.linear(flat, fn) * inv                                    # [b, t, 2H]
    pre = torch.sigmoid(mix[..., :H] * scale[0] + base[:H]) + spec["hc_eps"]
    post = spec["post_scale"] * torch.sigmoid(mix[..., H:] * scale[1] + base[H:]) \
        + spec["post_eps"]
    collapsed = (pre.unsqueeze(-1) * x).sum(dim=2)                    # [b, t, d]
    if spec.get("pre_scale", 1.0) != 1.0:
        collapsed = collapsed * spec["pre_scale"]
    return post, collapsed


def identity_hc_apply(streams: torch.Tensor, out: torch.Tensor,
                      post: torch.Tensor) -> torch.Tensor:
    """``streams[h] + post[h] * out`` for every stream, out of place; ``out``
    is promoted to the stack dtype as the inference ``y.float()`` is."""
    x = streams if streams.dtype == torch.float64 else streams.float()
    return x + post.unsqueeze(-1) * out.to(x.dtype).unsqueeze(-2)
