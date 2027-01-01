"""
Transformers-free differentiable Llama forward over native EXL3 weights.

Why this exists
---------------
The HF Transformers integration (``exllamav3/integration/transformers.py``)
turns an EXL3 model into a trainable graph by replacing only the linear
layers and letting stock Transformers supply norms/attention/RoPE. That works
in principle but couples training to a single Transformers version: the EXL3
Llama-3.2 weights were calibrated against transformers 4.45, and 5.x changed
``llama3`` RoPE handling, producing a correct-per-layer but garbage-overall
forward.

This module sidesteps that entirely. It reconstructs the Llama decoder forward
in plain, autograd-friendly PyTorch directly on top of exllamav3's *own* loaded
modules -- the same weights, RoPE settings (``RoPE.inv_freq``), norms and
attention scale that the native (correct) inference forward uses. There is no
``transformers`` import anywhere in the path, so it cannot be broken by an
upstream version bump.

The quantized base weights stay frozen and are reconstructed on the fly from
the trellis via ``LinearEXL3.get_weight_tensor()`` (orientation ``[in, out]``,
``y = x @ W``). Only the low-rank ``lora_a`` / ``lora_b`` adapters train, routed
through the gradchecked :class:`EXL3LoRAFunction`. The LM head is handled by the
streaming :func:`fused_linear_cross_entropy`, so the ``[tokens, vocab]`` logit
tensor is never materialized during training.

Scope: pre-norm decoders. Every norm / activation / scale is read from the
loaded modules (see ``backbone.norm_spec``), so one block forward covers
Llama/Mistral/Qwen2 (plain), Qwen3 (q/k-norm), Gemma3/4 (q/k/v-norm + sandwich
post-norms + GeGLU + alternating sliding/full window + per-layer head dims +
logit softcapping), the Qwen3.5/3.6 hybrid: GatedDeltaNet layers (a
differentiable gated delta rule -- see ``training.gdn``; the fla
``chunk_gated_delta_rule`` Triton kernel on CUDA fp16/bf16, the sequential
fp32 reference elsewhere) and gated full-attention layers (interleaved output
gate), AFMoE / Trinity blocks (a separate full-width attention output gate
keyed ``self_attn.gate_proj``, NoPE full-attention layers -- RoPE only on
the sliding layers -- muP embedding multiplier, four-norm sandwich blocks,
dense-first-N-layers), MuseGlimmer text towers (the same full-width attention
gate, scaleless q/k-norm with a q scale factor folded into sm_scale, sandwich
norms, per-layer RoPE theta with NoPE full-attention layers, an unweighted
norm on the token embeddings, and a logit pre-scale on the softcapped head),
Spark-X2.5 (a HEADWISE sigmoid attention output gate keyed ``self_attn.g_proj``
-- one scalar per q head broadcast over head_dim -- on 3:1 sliding/full
layers with per-layer RoPE theta and partial rotary on the full layers, GeGLU),
and BlockSparseMLP mixtures of experts with the std
softmax top-k
router (Qwen3-MoE, Qwen3.5-MoE incl. the shared expert + sigmoid shared
gate, and the Gemma4 MoE layout: routing + routed experts fed from the raw
post-attention residual through their own pre-norms, routed/shared post
norms, per-expert scale) or the "dots" sigmoid router (AFMoE: selection
bias, normalize-over-selected weights, routed scaling factor, ungated
shared expert) -- see ``_moe_out``, and Qwen3.8-Flash-Next (``qwen4_exp``):
the residual is a stack of 4 fp32 streams (``ExpandStreams``) that every
sublayer site mixes and injects through a differentiable gated-residual
hyper-connection in place of its pre-norm and residual add
(``training.hyperconnections``; ``_site_in`` / ``_site_out``), a final
combine-less mixer collapses the stack before the head (no final norm), the
GDN output norm is sigmoid-gated, the QSA sparse-attention layers are run as
dense attention (exact up to the indexer's threshold; longer sequences are
refused), and the PLE hashed n-gram layer between two early blocks is
reproduced on top of the inference loader's frozen table lookup
(``training.ple``; ``_run_ple``). It reduces bit-identically to
the original Llama
path when those features are absent. Still rejected loudly
(``assert_block_supported``): fused-qkvz GatedDeltaNet (Qwen3-Next layout),
grouped ds3-router MoE, the softplus headwise gate (Laguna), mHC
(Sinkhorn) hyper-connections, and non-NeoX RoPE (mRoPE and partial
rotary are accepted for text-only training). Sample packing is not
supported on GatedDeltaNet / ShortConv / PLE
models (the recurrence would carry state across packed document boundaries);
train them unpacked.

MoE target semantics: the familiar ``gate_proj``/``up_proj``/``down_proj``
names adapt DENSE MLPs and the always-active shared expert only. The routed
experts are opt-in via the explicit ``expert_gate_proj``/``expert_up_proj``/
``expert_down_proj`` target names (one adapter pair per expert per layer --
on a many-expert model that is a large trainable surface with sparse
per-expert gradients; see ``_MOE_EXPERT_TARGET_ALIASES``). The router gate
and the shared-expert gate stay frozen always.

MTP head (``mtp_model`` / ``mtp_targets``): the Qwen3.5/3.6 multi-token
prediction head -- the generator's self-speculative draft, a separate
component model the trunk's targets never reach -- can be trained next to the
trunk or ALONE on a frozen trunk. Its block(s) get the same differentiable
block forward; its input layer (two pre-fc norms + ``fc`` over
``[embedding | trunk final-norm state]``) and the generator's one-position
shift are reproduced in ``_forward_mtp``; its loss is the same shifted CE
through the shared LM head. ``freeze_trunk`` is the two-stage recipe (fit the
head to a finished trunk adapter). See ``backbone.mtp_layout`` for the
accepted layout.
"""

from __future__ import annotations
from typing import Callable, Iterable, Optional
import contextlib
import json
import math
import os
import re
import shutil
import tempfile
import torch
import torch.nn as nn

import torch.nn.functional as F

from . import backbone
from . import dsa_sparse
from . import vision
from . import quant_aware as _qa
from .qlora_linear import EXL3LoRAFunction, EXL3LoRAHadFunction, init_lora_a_
from .expert_bank import build_bank
from .fused_ce import (
    fused_linear_cross_entropy, fused_linear_cross_entropy_vocab_chunked,
    trainable_head_cross_entropy,
    DEFAULT_CHUNK, DEFAULT_VOCAB_CHUNK, IGNORE_INDEX,
)
from .gdn import (
    gdn_delta_rule_reference, gdn_causal_conv1d_silu, gdn_gated_rmsnorm,
    gdn_beta_g, kda_beta_g, kda_delta_rule_reference,
    gdp_beta_g, gdp_expand_qkv,
)
from .short_conv import shortconv_mix
from .hyperconnections import (
    expand_streams, gated_residual_mix, gated_residual_apply, streams_mean,
    mhc_mix, mhc_apply, mhc_head,
    wide_read, wide_write, identity_hc_mix, identity_hc_apply,
)
from .ple import ple_delta
from . import inkling as ink


def _row_slots(uids, table_uids):
    """``util.row_delta.row_slots`` (shared with the inference n-gram module).
    Imported lazily: the relative import is unavailable when this file is
    loaded standalone under the CPU tests' synthetic package, so fall back to
    the file next to this package."""
    try:
        from ..util.row_delta import row_slots
    except ImportError:
        import importlib.util as _ilu
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "util", "row_delta.py")
        spec = _ilu.spec_from_file_location("exl3_util_row_delta", path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        row_slots = mod.row_slots
    return row_slots(uids, table_uids)


# FlashAttention-2 fast path. exllamav3's own FA2 usage is inference-only
# (@torch.inference_mode kernels), so we use the upstream `flash_attn` package's
# autograd-capable flash_attn_func instead -- it has a real backward. Imported
# lazily and cached: the import pulls a CUDA extension, so it must not run at
# module-import time (CPU tests / no-GPU boxes). Returns None when unavailable,
# in which case the forward falls back to eager attention.
_FLASH_FN = None
_FLASH_TRIED = False



def _flash_attn_func():
    global _FLASH_FN, _FLASH_TRIED
    if not _FLASH_TRIED:
        _FLASH_TRIED = True
        try:
            from flash_attn import flash_attn_func
            _FLASH_FN = flash_attn_func
        except Exception:
            _FLASH_FN = None
    return _FLASH_FN


class _GradCaptureFn(torch.autograd.Function):
    """Identity on ``x`` whose output requires_grad (via tiny ``_leaf``) without
    registering ``x`` as an AccumulateGrad leaf, so ``x``'s GPU storage is freed
    as soon as downstream forward ops finish reading it, while backward captures
    ``dx`` into ``holder[0]``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, _leaf: torch.Tensor, holder: list):
        ctx.holder = holder
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ctx.holder[0] = grad_out
        ctx.holder = None
        return None, None, None


class _GradInjectFn(torch.autograd.Function):
    """Detach the recomputed output storage immediately before backward begins
    (returning a 1-element scalar) and unpack ``grad_out`` from ``offloader``
    only once backward starts, so ``out`` and ``grad_out`` never coexist."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, offloader, go_box: list):
        ctx.offloader = offloader
        ctx.go_box = go_box
        return torch.zeros(1, device=x.device, dtype=x.dtype)

    @staticmethod
    def backward(ctx, _grad_dummy: torch.Tensor):
        offloader = ctx.offloader
        go_packed = ctx.go_box.pop()
        ctx.offloader = None
        ctx.go_box = None
        g = offloader._unpack(go_packed)
        del go_packed
        return g, None, None


class _OffloadedCheckpointFn(torch.autograd.Function):
    """Gradient checkpoint that explicitly packs its input(s) through
    ``offloader`` (CPU RAM / disk spill) during forward and parks ``grad_out``
    through ``offloader`` during backward recomputation, keeping at most 2
    stream-stack tensors on GPU regardless of segment depth."""

    @staticmethod
    def forward(ctx, offloader, fn, x: torch.Tensor,
                aux: Optional[torch.Tensor], _dummy: torch.Tensor):
        ctx.offloader = offloader
        ctx.fn = fn
        ctx.x_req_grad = bool(x.requires_grad)
        ctx.x_packed = offloader._pack(x.detach())
        ctx.has_aux = aux is not None
        if aux is not None:
            ctx.aux_req_grad = bool(aux.requires_grad)
            ctx.aux_packed = offloader._pack(aux.detach())
        else:
            ctx.aux_req_grad = False
            ctx.aux_packed = None
        ctx.has_cuda = x.is_cuda
        if ctx.has_cuda:
            ctx.dev = x.device
            ctx.cuda_rng = torch.cuda.get_rng_state(x.device)
        ctx.cpu_rng = torch.get_rng_state()
        with torch.no_grad():
            out = fn(x, aux) if aux is not None else fn(x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        offloader = ctx.offloader
        fn = ctx.fn
        x_packed = ctx.x_packed
        x_req_grad = ctx.x_req_grad
        has_aux = ctx.has_aux
        aux_packed = ctx.aux_packed
        aux_req_grad = ctx.aux_req_grad
        has_cuda = ctx.has_cuda
        dev = getattr(ctx, "dev", None)
        cuda_rng = getattr(ctx, "cuda_rng", None)
        cpu_rng = ctx.cpu_rng
        ctx.offloader = ctx.fn = ctx.x_packed = ctx.aux_packed = None
        ctx.cuda_rng = ctx.cpu_rng = None

        go_box = [offloader._pack(grad_out.detach())]
        del grad_out

        x = offloader._unpack(x_packed)
        del x_packed
        x_holder = [None]
        if x_req_grad:
            with torch.enable_grad():
                _leaf_x = torch.zeros(1, device=x.device, requires_grad=True)
                x_box = [_GradCaptureFn.apply(x, _leaf_x, x_holder)]
            del x, _leaf_x
        else:
            x_box = [x]
            del x

        aux_holder = [None]
        aux_box = None
        if has_aux:
            aux = offloader._unpack(aux_packed)
            del aux_packed
            if aux_req_grad:
                with torch.enable_grad():
                    _leaf_a = torch.zeros(1, device=aux.device, requires_grad=True)
                    aux_box = [_GradCaptureFn.apply(aux, _leaf_a, aux_holder)]
                del aux, _leaf_a
            else:
                aux_box = [aux]
                del aux

        saved_cpu = torch.get_rng_state()
        saved_cuda = torch.cuda.get_rng_state(dev) if has_cuda else None
        try:
            torch.set_rng_state(cpu_rng)
            if has_cuda:
                torch.cuda.set_rng_state(cuda_rng, dev)
            with torch.enable_grad():
                if has_aux:
                    out_box = [fn(x_box.pop(), aux_box.pop())]
                else:
                    out_box = [fn(x_box.pop())]
                if out_box[0].requires_grad:
                    scalar = _GradInjectFn.apply(out_box.pop(), offloader, go_box)
                else:
                    out_box.clear()
                    go_box.clear()
                    scalar = None
        finally:
            torch.set_rng_state(saved_cpu)
            if has_cuda:
                torch.cuda.set_rng_state(saved_cuda, dev)

        if scalar is not None:
            scalar.backward()
            del scalar

        dx = x_holder[0]
        x_holder[0] = None
        daux = aux_holder[0] if has_aux else None
        aux_holder[0] = None
        return None, None, dx, daux, None


# Liger Triton kernels (optional). Fused RMSNorm (in-place backward -> less activation
# memory) and SiLU*mul (fewer intermediates). Imported lazily/cached (Triton CUDA
# kernels; must not import at module load on a CPU box). Returns
# (LigerRMSNormFunction, LigerSiLUMulFunction) or None when unavailable. These are
# real autograd Functions, so they slot into the differentiable forward directly.
_LIGER = None
_LIGER_TRIED = False


def _liger_ops():
    global _LIGER, _LIGER_TRIED
    if not _LIGER_TRIED:
        _LIGER_TRIED = True
        try:
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction
            _LIGER = (LigerRMSNormFunction, LigerSiLUMulFunction)
        except Exception:
            _LIGER = None
    return _LIGER


# fla's chunked gated delta rule (flash-linear-attention). The autograd-capable
# Triton kernel behind Qwen3.5/3.6's GatedDeltaNet layers -- the SAME kernel
# exllamav3's own inference prefill dispatches to (modules/gated_delta_net_fn/
# gated_delta_rule.py), so training and serving share numerics. Imported
# lazily/cached (Triton CUDA; must not import at module load on a CPU box).
# When unavailable, GDN layers fall back to the sequential fp32 reference in
# training.gdn -- correct but slow and memory-heavy at long sequence lengths.
_FLA_CHUNK_FN = None
_FLA_TRIED = False


def _fla_chunk_fn():
    global _FLA_CHUNK_FN, _FLA_TRIED
    if not _FLA_TRIED:
        _FLA_TRIED = True
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            _FLA_CHUNK_FN = chunk_gated_delta_rule
        except Exception:
            _FLA_CHUNK_FN = None
    return _FLA_CHUNK_FN


# Big-head (head_dim > 256) layers -- the Gemma global layers -- have no
# memory-efficient kernel in the training forward: FA2 caps at head_dim 256,
# exllamav3's bighead kernel is inference-only, and at head_dim > 256 torch SDPA
# can only pick the math backend (full [b, nq, t, t] score matrix -> the O(t^2)
# long-context OOM). FlexAttention was tried but its Triton kernel exceeds the
# shared-memory limit of a 24GB consumer card at this head dim (~512), and the
# backward needs more still. So under sample packing these layers run SDPA
# PER DOCUMENT (see _block_forward): each document attends only to itself, so the
# materialized scores are bounded by the longest document, not the full packed
# block -- the head-dim-agnostic O(sum t_doc^2) fallback.


DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"]

# Leaf name -> the role we expect it to play in the differentiable forward.
_ROLE_BY_LEAF = {
    "q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o",
    "gate_proj": "gate", "up_proj": "up", "down_proj": "down",
}

# GatedDeltaNet leaf -> the target names that select it. Lets the familiar
# Llama-style target list (q_proj/k_proj/v_proj/o_proj) adapt the analogous
# GDN projections on Qwen3.5/3.6 hybrid layers without per-arch target lists:
# the fused in_proj_qkv plays the q/k/v role, out_proj plays o, and the output
# gate in_proj_z rides with v_proj (it is a value-shaped projection; PEFT
# "all-linear" recipes adapt it too). The tiny scalar-per-head b/a projections
# are only adapted when named explicitly.
_GDN_TARGET_ALIASES = {
    "in_proj_qkv": ("in_proj_qkv", "qkv_proj", "q_proj", "k_proj", "v_proj"),
    "in_proj_z": ("in_proj_z", "z_proj", "v_proj"),
    "in_proj_b": ("in_proj_b", "b_proj"),
    "in_proj_a": ("in_proj_a", "a_proj"),
    "out_proj": ("out_proj", "o_proj"),
}

# KDA (GLM-5.3-Flash linear attention) leaf -> target names. qkv/o ride the
# Llama-style names like the Qwen GDN layout; beta and the low-rank forget /
# output gate projections (fp16, tiny: 128-wide bottlenecks) are adapted only
# when named explicitly.
_KDA_TARGET_ALIASES = {
    "qkv_proj": ("in_proj_qkv", "qkv_proj", "q_proj", "k_proj", "v_proj"),
    "b_proj": ("in_proj_b", "b_proj"),
    "f_a_proj": ("f_a_proj",),
    "f_b_proj": ("f_b_proj",),
    "g_a_proj": ("g_a_proj",),
    "g_b_proj": ("g_b_proj",),
    "o_proj": ("out_proj", "o_proj"),
}

# MLA (multi-head latent attention) leaf -> target names. The low-rank query
# pair answers to q_proj (both halves, PEFT-style "all the q path"), the
# latent kv_a projection to k_proj / v_proj (it is the only K/V linear: the
# kv_b up-projection is held as frozen tables on the inference side and is
# not adaptable), o_proj to itself.
_MLA_TARGET_ALIASES = {
    "q_a_proj": ("q_a_proj", "q_proj"),
    "q_b_proj": ("q_b_proj", "q_proj"),
    "kv_a_proj_with_mqa": ("kv_a_proj_with_mqa", "kv_a_proj", "k_proj", "v_proj"),
    "o_proj": ("o_proj",),
}

# DeepSeek-V4 attention leaf -> target names (checkpoint namespace attn.wq_a /
# wq_b / wkv / wo_a / wo_b). The q pair answers to q_proj, the single shared
# kv row to k_proj / v_proj, both halves of the grouped low-rank output
# projection to o_proj. The compressor projections (compressor.wkv / wgate)
# are frozen (never targets): they feed the compressed-window keys.
_DSV4_TARGET_ALIASES = {
    "wq_a": ("wq_a", "q_a_proj", "q_proj"),
    "wq_b": ("wq_b", "q_b_proj", "q_proj"),
    "wkv": ("wkv", "kv_proj", "k_proj", "v_proj"),
    "wo_a": ("wo_a", "o_a_proj", "o_proj"),
    "wo_b": ("wo_b", "o_b_proj", "o_proj"),
}

# ShortConv leaf -> the target names that select it (LFM2 / LFM2-MoE conv
# layers). Same idea as the GDN aliases: the fused in_proj ([hidden, 3*hidden]
# emitting b|c|x) plays the q/k/v role, out_proj plays o, so the familiar
# Llama-style target list adapts the conv mixer too, and LFM2's own
# checkpoint names (in_proj/out_proj) select them directly. conv_in_proj /
# conv_out_proj pick the conv layers alone (out_proj also names the
# attention output projection on LFM2's self_attn layers, which the plain
# attention path adapts under o_proj).
_SHORTCONV_TARGET_ALIASES = {
    "in_proj": ("in_proj", "conv_in_proj", "q_proj", "k_proj", "v_proj"),
    "out_proj": ("out_proj", "conv_out_proj", "o_proj"),
}

# Routed-expert leaf -> the target names that select it. The routed experts
# deliberately do NOT alias the plain gate_proj/up_proj/down_proj names: on a
# many-expert model (Qwen3.5-MoE class) that would silently attach one adapter
# pair per expert per layer -- hundreds of thousands of tiny adapters with
# sparse gradients (each expert sees only its routed tokens) -- which is
# exactly the trap the mainstream MoE-LoRA recipes avoid by training
# attention + the dense/shared paths only. Adapting the routed experts is
# opt-in via these explicit names. The router gate and shared-expert gate are
# never adapted (top-k selection is discontinuous; standard recipes freeze
# the router).
_MOE_EXPERT_TARGET_ALIASES = {
    "gate_proj": ("expert_gate_proj",),
    "up_proj": ("expert_up_proj",),
    "down_proj": ("expert_down_proj",),
}

# Latent MoE (NemoChonk) projections around the routed experts: one dense
# [hidden -> latent] / [latent -> hidden] pair per MoE layer, on every token's
# routed path. Adapted only when named: by role (latent_in_proj /
# latent_out_proj) or by the checkpoint leaf.
_MOE_LATENT_TARGET_ALIASES = {
    "latent_in": ("latent_in_proj", "routed_expert_down_proj"),
    "latent_out": ("latent_out_proj", "routed_expert_up_proj"),
}

# Gated DeltaProduct (NemoChonk linear attention) leaf -> target names. q/k/v/o
# are separate linears under the Llama-style names; the output gate rides
# with v_proj as on the Qwen GDN layout; the per-head beta / decay projections
# are adapted only when named.
_GDP_TARGET_ALIASES = {
    "q_proj": ("q_proj",),
    "k_proj": ("k_proj",),
    "v_proj": ("v_proj",),
    "o_gate_proj": ("o_gate_proj", "in_proj_z", "z_proj", "v_proj"),
    "beta_proj": ("beta_proj", "in_proj_b", "b_proj"),
    "decay_proj": ("decay_proj", "in_proj_a", "a_proj"),
    "o_proj": ("o_proj", "out_proj"),
}


_FLA_KDA_FN = None
_FLA_KDA_TRIED = False


def _fla_kda_fn():
    """fla's autograd-capable chunked KDA kernel (``fla.ops.kda.chunk_kda``),
    or None. The vendored copy in ``exllamav3.vendor.fla`` is forward-only
    (inference prefill), so training needs the installed package."""
    global _FLA_KDA_FN, _FLA_KDA_TRIED
    if _FLA_KDA_TRIED:
        return _FLA_KDA_FN
    _FLA_KDA_TRIED = True
    try:
        from fla.ops.kda import chunk_kda
        _FLA_KDA_FN = chunk_kda
    except Exception:
        _FLA_KDA_FN = None
    return _FLA_KDA_FN


def _rotate_half_neox(x: torch.Tensor) -> torch.Tensor:
    # Matches exllamav3.util.rope._rotate_half_neox: split the head dim in half.
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _lr_group_layer_match(w, layers, block_meta) -> bool:
    """Does wrapper ``w`` fall in the ``layers`` selection of an lr_groups spec?
    Entries: block indices (int or "a-b" inclusive ranges, trunk blocks only),
    or the keywords ``global_attention`` / ``sliding_attention`` (the HF
    ``layer_types`` names: a block's attention is global when its metadata
    ``sliding_window`` is -1). OR across entries."""
    bi = getattr(w, "block_index", None)
    if bi is None or getattr(w, "in_mtp", False):
        return False
    for ent in layers:
        if isinstance(ent, str) and ent in ("global_attention", "sliding_attention"):
            if block_meta is None or bi >= len(block_meta):
                raise ValueError(f"lr_groups: '{ent}' needs the block metadata")
            sw = int(block_meta[bi].get("sliding_window", -1) or -1)
            if (sw <= 0) == (ent == "global_attention"):
                return True
            continue
        if isinstance(ent, str) and "-" in ent.strip("-"):
            lo, hi = ent.split("-", 1)
            if int(lo) <= bi <= int(hi):
                return True
            continue
        if bi == int(ent):
            return True
    return False


def _lr_group_module_match(key: str, modules) -> bool:
    """Does module ``key`` (the native key, e.g.
    ``model.layers.5.self_attn.q_proj``) match one of the ``modules`` patterns?
    A pattern is a plain SUBSTRING of the key (``layers.5.``, ``q_proj``,
    ``language_model.layers.11.``) -- dots are literal, so ``layers.5.`` does
    not catch layer 53 -- or, with a ``re:`` prefix, a regex searched in it."""
    for pat in modules:
        pat = str(pat)
        if pat.startswith("re:"):
            if re.search(pat[3:], key):
                return True
        elif pat in key:
            return True
    return False


def _lr_spec_list(val) -> list:
    """Normalize a ``modules`` / ``layers`` selector value to a list without
    treating scalar ``0`` as falsy/empty (R2-26 / R3-45)."""
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return list(val)
    return [val]


def parse_lr_group_specs(specs):
    """Parse ``--lr-groups`` entries into the dict form ``NativeLlamaQLoRA.param_groups``
    takes (``{"name", "lr" | "lr_mul", "modules": [...], "layers": [...]}``).

    Each entry is a JSON object (what the YAML launcher forwards for an
    ``lr_groups:`` list) or the compact ``NAME:LR:SEL[,SEL...]``: LR is absolute
    (``1e-5``) or a multiplier on --lr (``x0.25``); a SEL is a block selector when
    it is ``L<idx>`` / ``L<a>-<b>`` / ``global_attention`` / ``sliding_attention``,
    otherwise a module-key substring (``layers.5.``, ``q_proj``) or ``re:<regex>``.
    Returns ``None`` for no groups."""
    if not specs:
        return None
    out = []
    for i, s in enumerate(specs):
        s = str(s).strip()
        if not s:
            continue
        if s.startswith("{"):
            d = json.loads(s)
            if not isinstance(d, dict):
                raise ValueError(f"--lr-groups entry {i}: expected a JSON object, got {s!r}")
            # Normalize scalar selectors (e.g. layers: 0 or modules: "q_proj")
            # up front so logging and matching see identical list forms.
            if "modules" in d and d["modules"] is not None:
                d["modules"] = _lr_spec_list(d["modules"])
            if "layers" in d and d["layers"] is not None:
                d["layers"] = _lr_spec_list(d["layers"])
            out.append(d)
            continue
        parts = s.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"--lr-groups entry {i}: expected NAME:LR:SEL[,SEL...] or a "
                             f"JSON object, got {s!r}")
        name, lr_s, sels = parts
        d = {"name": name or f"lr_group_{i}"}
        if lr_s.lower().startswith("x"):
            d["lr_mul"] = float(lr_s[1:])
        else:
            d["lr"] = float(lr_s)
        modules, layers = [], []
        for sel in filter(None, (x.strip() for x in sels.split(","))):
            if sel in ("global_attention", "sliding_attention"):
                layers.append(sel)
            elif re.fullmatch(r"L\d+(-\d+)?", sel):
                body = sel[1:]
                layers.append(body if "-" in body else int(body))
            else:
                modules.append(sel)
        if modules:
            d["modules"] = modules
        if layers:
            d["layers"] = layers
        out.append(d)
    return out or None


def describe_lr_groups(groups) -> str:
    """One-line summary of ``--lr-groups`` for the log / run CSV."""
    if not groups:
        return ""
    parts = []
    for g in groups:
        lr = f"{g['lr']:.2e}" if "lr" in g else f"x{g['lr_mul']:g}"
        mods = _lr_spec_list(g.get("modules"))
        lays = _lr_spec_list(g.get("layers"))
        sel = ",".join(list(map(str, mods)) +
                       [f"L{x}" if not str(x).endswith("_attention") else str(x)
                        for x in lays])
        parts.append(f"{g.get('name', '?')}={lr}[{sel}]")
    return " ".join(parts)


def adapter_has_no_linear(directory: str) -> bool:
    """True when ``directory`` is an adapter that trained NO per-linear
    LoRA: ``adapter_config.json`` names no target_modules and neither
    ``adapter_model.safetensors`` nor the pissa sidecar exists (targets []
    with trainable_tokens / train_ple / modules_to_save -- stage 1 of the
    trained-token-rows recipe). Resuming such a dir into a run WITH targets
    is that recipe's stage 2, a new run from the trainer's point of view;
    :meth:`NativeLlamaQLoRA.load_adapter` and the trainer's dataset check
    both key off this. A config that names targets but lacks the tensors is
    a broken checkpoint, not a rows-only one."""
    config_path = os.path.join(directory, "adapter_config.json")
    if not os.path.exists(config_path) \
            or os.path.exists(os.path.join(directory, "pissa_init.safetensors")) \
            or os.path.exists(os.path.join(directory, "adapter_model.safetensors")):
        return False
    with open(config_path, encoding="utf8") as f:
        return not json.load(f).get("target_modules")


def resolve_lr_groups(wrappers, block_meta, specs: list[dict], base_lr: float,
                      weight_decay: float) -> tuple[list, list[dict]]:
    """Split the adapted wrappers' LoRA params into the default group and one
    optimizer param group per ``lr_groups`` spec (axolotl's ``lr_groups``
    knob, extended with layer selection).

    Each spec is a dict: ``name`` (label), ``lr`` (absolute) or ``lr_mul``
    (times ``base_lr``), and the selection -- ``modules`` (key substrings /
    ``re:`` regexes, see :func:`_lr_group_module_match`) and/or ``layers``
    (block indices, ``"a-b"`` ranges, ``global_attention`` /
    ``sliding_attention``; see :func:`_lr_group_layer_match`); a wrapper
    must satisfy every selection key given (AND across keys, OR within one).
    Specs apply in order, first match wins; a wrapper matched by none stays
    in the default group. A spec that matches nothing is an error (a typo
    would otherwise silently train at the base LR). Returns ``(default_params,
    groups)`` with ``groups[i] = {"params", "lr", "weight_decay", "name"}``.
    """
    assigned: dict[int, int] = {}          # id(wrapper) -> spec index
    for si, spec in enumerate(specs):
        if not isinstance(spec, dict):
            raise ValueError(f"lr_groups entry {si} must be a mapping, got {spec!r}")
        modules = _lr_spec_list(spec.get("modules"))
        layers = _lr_spec_list(spec.get("layers"))
        if isinstance(modules, str):
            modules = [modules]
        if isinstance(layers, (str, int)):
            layers = [layers]
        if not modules and not layers:
            raise ValueError(f"lr_groups entry {spec.get('name', si)!r} selects nothing "
                             f"(give modules and/or layers)")
        if ("lr" in spec) == ("lr_mul" in spec):
            raise ValueError(f"lr_groups entry {spec.get('name', si)!r} needs exactly one "
                             f"of lr / lr_mul")
        hit = 0
        for w in wrappers:
            if id(w) in assigned:
                continue
            if modules and not _lr_group_module_match(w.key, modules):
                continue
            if layers and not _lr_group_layer_match(w, layers, block_meta):
                continue
            assigned[id(w)] = si
            hit += 1
        if hit == 0:
            raise ValueError(
                f"lr_groups entry {spec.get('name', si)!r} matched no adapted module "
                f"(modules={modules}, layers={layers}); example keys: "
                f"{[w.key for w in wrappers[:3]]}")
    default: list = []
    groups = [{"params": [], "weight_decay": weight_decay,
               "lr": float(s["lr"]) if "lr" in s else float(base_lr) * float(s["lr_mul"]),
               "name": str(s.get("name", f"lr_group_{i}"))}
              for i, s in enumerate(specs)]
    for w in wrappers:
        si = assigned.get(id(w))
        (default if si is None else groups[si]["params"]).extend([w.lora_a, w.lora_b])
    return default, groups


# ---------------------------------------------------------------------------
# LoRA padding (EXL3 pads every Linear's in/out width up to a multiple of 128;
# adapters are sized from the PADDED widths so their math matches the padded
# activations, but the padded slice -- lora_a rows >= in_real, lora_b columns
# >= out_real -- is outside the real model: a non-zero value there is an extra
# hidden unit no BF16 merge can reproduce). The helpers below keep it exactly
# zero: zeroed at creation / init / load, gradient-masked during training (a
# zero-gradient Adam/AdamW step leaves a zero exactly zero, weight decay
# included), asserted at save. A layer without padding never calls any of it.
# ---------------------------------------------------------------------------
def lora_pad_bounds(linear, in_features: int, out_features: int) -> tuple[int, int]:
    """The wrapped Linear's REAL (unpadded) in/out widths; the padded widths
    themselves for a layer type that does not record them (mocks)."""
    return (int(getattr(linear, "in_features_unpadded", in_features)),
            int(getattr(linear, "out_features_unpadded", out_features)))


@torch.no_grad()
def zero_lora_padding_(a: Optional[torch.Tensor], b: Optional[torch.Tensor],
                       in_real: int, out_real: int, count: bool = True) -> float:
    """Zero ``a[in_real:, :]`` and ``b[:, out_real:]`` in place (trainer
    orientation: a ``[in, r]``, b ``[r, out]``). Returns the sum of squares
    that was dropped (0.0 when ``count`` is False or nothing was padded)."""
    dropped = 0.0
    if a is not None and in_real < a.shape[0]:
        s = a[in_real:, :]
        if count:
            dropped += float(s.float().pow(2).sum())
        s.zero_()
    if b is not None and out_real < b.shape[1]:
        s = b[:, out_real:]
        if count:
            dropped += float(s.float().pow(2).sum())
        s.zero_()
    return dropped


def lora_padding_is_zero(a: Optional[torch.Tensor], b: Optional[torch.Tensor],
                         in_real: int, out_real: int) -> bool:
    if a is not None and in_real < a.shape[0] and bool(a[in_real:, :].any()):
        return False
    if b is not None and out_real < b.shape[1] and bool(b[:, out_real:].any()):
        return False
    return True


def _mask_pad_rows(n: int):
    def hook(g: torch.Tensor) -> torch.Tensor:
        g = g.clone()
        g[n:, :] = 0
        return g
    return hook


def _mask_pad_cols(n: int):
    def hook(g: torch.Tensor) -> torch.Tensor:
        g = g.clone()
        g[:, n:] = 0
        return g
    return hook


def register_lora_pad_hooks(a: torch.Tensor, b: torch.Tensor,
                            in_real: int, out_real: int) -> None:
    """Tensor hooks on the fp32 masters that zero the padded slice of every
    incoming gradient. They fire inside autograd, before AccumulateGrad, so
    every path that produces a gradient (fused Functions, the dropout branch,
    grad accumulation, the DDP all_reduce of ``.grad``, the CPU offload
    optimizer) only ever sees a masked one. Registered only on the padded
    side(s)."""
    if in_real < a.shape[0]:
        a.register_hook(_mask_pad_rows(in_real))
    if out_real < b.shape[1]:
        b.register_hook(_mask_pad_cols(out_real))


class DiffLinear(nn.Module):
    """
    Differentiable linear over a frozen native ``Linear`` module.


    The frozen effective weight is reconstructed on every call from the EXL3
    trellis (or read directly for an fp16 inner layer) via ``get_weight_tensor``
    and treated as a constant -- no gradient ever flows into the quantized base.
    Optionally carries trainable LoRA ``a``/``b`` (fp32 master weights); when
    absent the layer is a pure frozen projection. Either way the forward/backward
    runs through the gradchecked :class:`EXL3LoRAFunction`, which recomputes the
    weight in the backward pass instead of stashing it (activation-memory win).

    Shapes: ``a`` is ``[in, r]``, ``b`` is ``[r, out]`` (``y = x @ W + s·x@a@b``).

    ``adapter_enabled`` (default True) gates the whole trainable surface at
    call time: when False the forward is the PURE frozen base projection --
    no LoRA term AND no PiSSA offset (the offset exists only to cancel the
    pissa-initialized adapter; dropping them together reproduces the exact
    base weight ``W_q``). This is how a preference-training reference model
    (DPO/KTO) is realized without a second model copy -- see
    ``NativeLlamaQLoRA.adapters_disabled``.
    """

    # Class default so headless instances (tests build nets via __new__) and
    # pre-toggle checkpoints behave as before.
    adapter_enabled = True

    # Class default for the same reason: a headless instance has no wrapped
    # linear to take trellis parts from, so it uses the legacy closure path.
    _trellis_parts = None
    _had = None

    # Index of the decoder block this linear belongs to (0-based, within its
    # own stack: the trunk's blocks, or the MTP head's), set by the net at
    # construction; None for a headless / standalone wrapper. Read by the
    # per-group learning-rate selection (``lr_groups``: ``layers`` / the
    # ``global_attention`` / ``sliding_attention`` keywords).
    block_index = None
    in_mtp = False


    # Quantization-aware training mode (training.quant_aware): "" = off (the
    # default; eval/validate paths and pre-feature checkpoints are exact).
    # configure_quant_aware() sets these per adapted wrapper; nothing here is
    # persisted -- it is run configuration, reapplied by the trainer.
    qa_mode = ""
    qa_sigma = None       # [out] fp32 per-channel error scale (incl. scale knob)
    qa_state = None       # shared {"tick", "seed"} dict owned by the net
    qa_layer_id = 0       # stable per-layer seed offset

    # Padding / output-trimming defaults so headless instances (built via
    # __new__) behave as unpadded, untrimmed linears (M07).
    trim_padded_out = False
    out_real = None

    # NOTE: Do NOT define a class attribute `lora_drop = None` here! Assigning
    # `self.lora_drop = nn.Dropout(...)` registers it in `self._modules`, NOT
    # `self.__dict__`, so a class attribute would shadow `_modules["lora_drop"]`
    # and silently disable LoRA dropout (R2-02). Initialized per-instance in
    # __init__; readers use getattr(self, "lora_drop", None) for headless mocks.

    # Whether the frozen Linear's bias enters the forward. Class default so
    # headless instances behave as before. False on MoE ROUTERS: the inference
    # routing kernels multiply by the raw gate weight (HF's bias-free
    # F.linear), and a checkpoint "gate.bias" tensor (DeepSeek-V4) is the
    # selection bias -- loaded by the Linear as an ordinary bias it would
    # otherwise reach the logits twice over (see _moe_out).
    use_bias = True

    def __init__(
        self,
        linear: nn.Module,
        r: int = 0,
        alpha: float = 16.0,
        use_rslora: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        dropout: float = 0.0,
        use_bias: bool = True,
    ):
        super().__init__()
        assert backbone.is_loaded(linear), \
            "native Linear must be loaded (have .inner) before wrapping"
        self.linear = linear                 # frozen; holds trellis / fp16 weight
        self.use_bias = bool(use_bias)
        self.key = linear.key
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.compute_dtype = compute_dtype
        self.r = r
        self.lora_alpha = float(alpha)
        self.use_rslora = use_rslora
        # Record real (unpadded) widths and output-trimming for BOTH adapted
        # (r > 0) and frozen (r == 0) linears so forward matches Linear.forward
        # on padded dimensions (M07).
        self.in_real, self.out_real = lora_pad_bounds(
            linear, self.in_features, self.out_features)
        self.has_padding = (self.in_real < self.in_features
                            or self.out_real < self.out_features)
        self.trim_padded_out = bool(getattr(linear, "trim_padded_out", False))
        # PEFT-style lora_dropout: initialized per-instance (never as a class
        # attribute, which would shadow _modules["lora_drop"]).
        self.lora_drop = None

        if r > 0:
            denom = (r ** 0.5) if use_rslora else r
            self.scale = float(alpha) / float(denom)
            dev = backbone.linear_device(self.linear)
            # B starts at zero so the adapter is a no-op at init (training begins
            # from the exact base model); A uses the PEFT kaiming init. An SVD init
            # (lora_init.apply_init_lora) may overwrite both afterwards.
            self.lora_a = nn.Parameter(torch.empty(self.in_features, r, dtype=torch.float32, device=dev))
            self.lora_b = nn.Parameter(torch.zeros(r, self.out_features, dtype=torch.float32, device=dev))
            init_lora_a_(self.lora_a, self.in_features)
            # EXL3 pads in/out widths up to a multiple of 128; the padded rows
            # of A / columns of B are outside the real model and must stay
            # exactly zero (zeroed here, gradient-masked for the whole run,
            # asserted at save -- see lora_pad_bounds). Unpadded layers pay
            # nothing: no hook, no mask.
            if self.has_padding:
                zero_lora_padding_(self.lora_a, self.lora_b,
                                   self.in_real, self.out_real, count=False)
                register_lora_pad_hooks(self.lora_a, self.lora_b,
                                        self.in_real, self.out_real)
            # PEFT-style lora_dropout: dropout on the LoRA branch's input only,
            # the frozen base path always sees the undropped x. Train-time only
            # (nn.Dropout is identity in eval; forward also gates on training).
            if dropout > 0.0:
                self.lora_drop = nn.Dropout(dropout)
        else:
            self.scale = 1.0
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

        # Frozen PiSSA offset (see lora_init): when set, the frozen weight is
        # served as W_q - scale·(a0@b0), realizing the PiSSA residual base
        # without touching the trellis. Not persisted in state_dict -- the
        # adapter save/load path round-trips it via pissa_init.safetensors.
        # The on-device copies live in the COMPUTE dtype (the closure casts to
        # it on every reconstruction regardless, so this is bit-identical for
        # training while halving the offsets' VRAM); the exact fp32 factors are
        # kept on CPU (init_a0_master/init_b0_master) for the sidecar, the
        # converted export and apply_to_native, where fp16/bf16-level
        # cancellation against the fp32 adapter would poison the tiny delta.
        self.register_buffer("init_a0", None, persistent=False)
        self.register_buffer("init_b0", None, persistent=False)
        self.init_a0_master: Optional[torch.Tensor] = None
        self.init_b0_master: Optional[torch.Tensor] = None

        # The wrapped native Linear (an exllamav3 ABC Module, not an nn.Module)
        # holds its weights as plain tensors / buffers, never nn.Parameters, so
        # there is nothing to freeze: no gradient can ever reach the base.

        # Activation-side-transform pieces (audit A1): (inner_fn, suh, svh)
        # for a standard trellis linear, None for fp16/nonstandard inners.
        # When present (and quant-aware is off / mode isn't "legacy") the
        # forward takes EXL3LoRAHadFunction, which skips the four full-weight
        # transform passes + cast of get_weight_tensor on every dequant.
        # Everything lives in the compute dtype (S35 Tier-2 item 1): the
        # reconstruct kernel emits it directly and suh/svh/had are pre-cast
        # once, so the Function's per-call .to() casts are all no-ops.
        self._trellis_parts = backbone.frozen_trellis_parts(linear, compute_dtype)
        self._had = None
        if self._trellis_parts is not None:
            suh = self._trellis_parts[1]
            self._had = backbone.hadamard_128(suh.device, suh.dtype)

    @torch.no_grad()
    def set_init_offset(self, a0: torch.Tensor, b0: torch.Tensor) -> float:
        """Install the frozen PiSSA offset factors (fp32, adapter shapes).
        The padded slice is zeroed first (the padded base weight is zero
        there, so the SVD factors are only numerically ~0); returns the
        energy dropped, 0.0 for an unpadded layer."""
        assert self.r > 0
        dev = backbone.linear_device(self.linear)
        assert a0.shape == self.lora_a.shape and b0.shape == self.lora_b.shape
        self.init_a0_master = a0.detach().to("cpu", torch.float32).clone()
        self.init_b0_master = b0.detach().to("cpu", torch.float32).clone()
        dropped = 0.0
        if self.has_padding:
            dropped = zero_lora_padding_(self.init_a0_master, self.init_b0_master,
                                         self.in_real, self.out_real)
        self.init_a0 = self.init_a0_master.to(dev, self.compute_dtype).contiguous()
        self.init_b0 = self.init_b0_master.to(dev, self.compute_dtype).contiguous()
        return dropped

    @torch.no_grad()
    def zero_padding_(self) -> float:
        """Force the adapter's padded slice back to exactly zero (after an
        init / load wrote the whole tensor); returns the energy dropped."""
        if self.r <= 0 or not self.has_padding:
            return 0.0
        return zero_lora_padding_(self.lora_a, self.lora_b, self.in_real, self.out_real)

    def assert_padding_zero(self) -> None:
        if self.r <= 0 or not self.has_padding:
            return
        ok = lora_padding_is_zero(self.lora_a, self.lora_b, self.in_real, self.out_real)
        if ok and self.init_a0_master is not None:
            ok = lora_padding_is_zero(self.init_a0_master, self.init_b0_master,
                                      self.in_real, self.out_real)
        if not ok:
            raise RuntimeError(
                f"LoRA padding is non-zero on {self.key}: adapter a{tuple(self.lora_a.shape)}/"
                f"b{tuple(self.lora_b.shape)} has weight outside the real "
                f"[{self.in_real}, {self.out_real}] layer -- refusing to save")

    def _weight_closure(self):
        wfn = backbone.frozen_weight_closure(self.linear, self.compute_dtype)
        if self.init_a0 is None:
            return wfn
        # PiSSA residual base: subtract the frozen principal component on every
        # reconstruction (forward AND the backward recompute -- the closure is
        # what EXL3LoRAFunction re-invokes, so grads see the residual too). The
        # product runs in the compute dtype: the result is stored at that
        # precision regardless, and the rank-r matmul is noise next to the
        # trellis dequant inside wfn (which --profile-dequant still times).
        # Fused out-of-place addmm: never materializes the [in, out] a0@b0
        # product as a separate temporary (in-place on w is unsafe -- for an
        # fp16 inner layer wfn can return the stored weight itself).
        a0, b0, s = self.init_a0, self.init_b0, self.scale

        def residual_fn():
            w = wfn()
            if a0.dtype != w.dtype:      # off-dtype path (e.g. float64 tests)
                return w - s * (a0.to(w.dtype) @ b0.to(w.dtype))
            return torch.addmm(w, a0, b0, alpha=-s)

        return residual_fn

    def _weight_closure_qa(self):
        """The frozen-weight closure with the quantization-aware perturbation
        (training.quant_aware) composed on top when a mode is active; the
        plain closure otherwise (off / eval -- exact weights always)."""
        return _qa.wrap_weight_closure(self, self._weight_closure())

    def _qa_active(self) -> bool:
        return bool(self.qa_mode) and self.qa_sigma is not None and self.training

    def _lora_drop_term(self, xc: torch.Tensor) -> torch.Tensor:
        """The LoRA branch on the DROPPED input, through plain autograd
        (grads reach the fp32 masters through the .to casts, same as the
        fused Functions' cast-back)."""
        dropped = self.lora_drop(xc)
        if xc.dtype == torch.float16:
            # Avoid fp16 pre-scale overflow in low-rank matmuls / backward (M05).
            a = self.lora_a.to(torch.float32)
            b = self.lora_b.to(torch.float32)
            return (self.scale * ((dropped.to(torch.float32) @ a) @ b)).to(xc.dtype)
        a = self.lora_a.to(xc.dtype)
        b = self.lora_b.to(xc.dtype)
        return self.scale * ((dropped @ a) @ b)

    def _maybe_trim_out(self, y: torch.Tensor) -> torch.Tensor:
        if (self.trim_padded_out and self.out_real is not None
                and self.out_real < self.out_features):
            return y[..., :self.out_real].contiguous()
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.to(self.compute_dtype)
        # Match Linear.forward (M07): zero-extend inputs narrower than the
        # padded weight width (e.g. hidden_size not divisible by pad_to=128).
        if xc.shape[-1] < self.in_features:
            xc = F.pad(xc, (0, self.in_features - xc.shape[-1]))

        # lora_dropout: the fused Functions share ONE input between the frozen
        # base matmul and the LoRA branch, but PEFT dropout must hit only the
        # branch input. So with dropout live, run the fused op adapter-free
        # (keeping bias and the pissa offset -- those belong to the effective
        # frozen base) and add the low-rank term on the dropped input outside.
        # Taken only while training with p > 0: eval and p=0 keep the fused
        # path, so parity/gradcheck numerics are untouched. Incompatible with
        # quant_aware=ste (rejected at configure time): ste's closure relies
        # on the un-dropped branch cancelling its -delta term.
        lora_drop = getattr(self, "lora_drop", None)
        drop_lora = (lora_drop is not None and self.training
                     and self.adapter_enabled and self.lora_a is not None)

        # Fast path (audit A1): trellis inner + activation-side transforms.
        # Quant-aware runs need the full-weight closure to perturb, so they
        # (and --dequant-mode legacy) fall through to the original path.
        parts = self._trellis_parts
        if parts is not None and not self._qa_active() \
                and backbone.dequant_mode() == "fast":
            inner_fn, suh, svh = parts
            had = self._had if self._had is not None \
                else backbone.hadamard_128(suh.device, suh.dtype)
            bias = self._bias()
            if not self.adapter_enabled:
                # Reference view: pure frozen base -- no LoRA, no pissa offset.
                y = EXL3LoRAHadFunction.apply(
                    xc, None, None, bias, 1.0,
                    inner_fn, suh, svh, had, None, None, 1.0)
                return self._maybe_trim_out(y)
            if drop_lora:
                y = EXL3LoRAHadFunction.apply(
                    xc, None, None, bias, 1.0,
                    inner_fn, suh, svh, had,
                    self.init_a0, self.init_b0, self.scale)
                return self._maybe_trim_out(y + self._lora_drop_term(xc))
            y = EXL3LoRAHadFunction.apply(
                xc, self.lora_a, self.lora_b, bias, self.scale,
                inner_fn, suh, svh, had,
                # PiSSA residual base as a low-rank activation term instead of
                # the per-reconstruction full-weight addmm of _weight_closure.
                self.init_a0, self.init_b0, self.scale)
            return self._maybe_trim_out(y)

        if not self.adapter_enabled:
            # Reference view: pure frozen base -- no LoRA term, no pissa offset
            # (backbone.frozen_weight_closure directly, bypassing the residual).
            y = EXL3LoRAFunction.apply(
                xc, None, None,
                self._bias(),
                1.0,
                backbone.frozen_weight_closure(self.linear, self.compute_dtype),
            )
            return self._maybe_trim_out(y)
        if drop_lora:
            # Closure includes the pissa residual and any quant-aware NOISE
            # perturbation; only the trainable low-rank term moves outside.
            y = EXL3LoRAFunction.apply(
                xc, None, None,
                self._bias(),
                1.0,
                self._weight_closure_qa(),
            )
            return self._maybe_trim_out(y + self._lora_drop_term(xc))
        y = EXL3LoRAFunction.apply(
            xc, self.lora_a, self.lora_b,
            self._bias(),
            self.scale,
            self._weight_closure_qa(),
        )
        return self._maybe_trim_out(y)

    def _bias(self):
        if not self.use_bias:
            return None
        return backbone.frozen_bias(self.linear, self.compute_dtype)

    def extra_repr(self) -> str:
        ld = getattr(self, "lora_drop", None)
        return (f"key={self.key}, in={self.in_features}, out={self.out_features}, "
                f"r={self.r}, compute_dtype={self.compute_dtype}"
                f"{', pissa_offset' if self.init_a0 is not None else ''}"
                f"{f', dropout={ld.p}' if ld is not None else ''}")


class NativeLlamaQLoRA(nn.Module):
    """
    Differentiable Llama decoder built on a loaded exllamav3 ``Model``.

    Construct from a model already loaded with native exllamav3 (the path that
    forwards correctly on the quantized weights), then train LoRA adapters with
    a plain PyTorch loop -- no HuggingFace Transformers anywhere.

    Example::

        from exllamav3 import Config, Model
        from exllamav3.training.native_llama import NativeLlamaQLoRA

        config = Config.from_directory(model_dir)
        model = Model.from_config(config)
        model.load(device="cuda:0")
        net = NativeLlamaQLoRA(model, r=16, alpha=32,
                               target_modules=["q_proj", "v_proj"])
        loss = net.compute_loss(input_ids, labels)   # fused-CE, frozen head
        loss.backward()
        ...
        net.save_adapter("out/pirate")               # PEFT format
    """

    # Class-level defaults for the optional feature flags so the helper methods are
    # safe on a headless instance built via __new__ (the CPU tests construct nets that
    # way to exercise _norm/_block_forward without a real model). Instance __init__
    # overrides these. NOTE: only non-parameter flags get class defaults -- a class
    # attribute that shadows a registered nn.Parameter (embed_lora_a, ...) would hide
    # it from nn.Module's __getattr__, so those are read via getattr() in the accessor.
    use_liger = False
    offload_activations = False
    offload_mode = "async"
    _offloader = None
    init_lora = "default"
    lora_dropout = 0.0
    # Quant-aware training (training.quant_aware): shared {"tick", "seed"}
    # state when a mode is enabled via set_quant_aware(), else None (exact
    # weights; the default -- eval/validate and old checkpoints unaffected).
    _qa_state = None
    quant_aware = "none"
    quant_aware_scale = 1.0
    # When True (via the adapters_disabled() context manager) the forward runs
    # as the PURE frozen base model: per-linear LoRA + pissa offsets off, the
    # trainable/LoRA embedding and LM head ignored. Used for the reference-model
    # logprobs in preference training (DPO/KTO) -- the PEFT "disable adapter"
    # trick, so no second model copy is ever loaded.
    _adapters_off = False
    # Trained token rows (trainable_tokens): how the head columns for those
    # tokens are handled ("tied" / "separate" / "off"). Class default for
    # headless instances; the Parameters themselves are read via getattr.
    trainable_tokens_head = "off"

    # EBFT feature taps (collect_hidden): (set[int] block idxs, [b,P] positions
    # or None) while active, else None. Class default so older pickles/subclasses
    # without the attribute still run the forward untapped.
    _collect_spec = None
    # Stream-stack residual (Qwen3.8-Flash-Next gated-residual hyper-
    # connections): hc_mult parallel fp32 streams, 0 = the ordinary [b, t, d]
    # residual. Class defaults so headless test nets take the plain path.
    hc_mult = 0
    final_mixer_spec = None     # the final GatedResidual mixer's spec, or None
    # Block attention residuals (Inkling2; training.inkling): the block-state
    # stack width, the final collapse spec + its device, and the order the
    # blocks execute in as (block index, pass instance) -- a looped model runs
    # a range of layers several times. None / empty on every other arch.
    res_max_blocks = 0
    res_output_spec = None
    res_output_device = None
    layer_plan = None
    has_inkling = False
    # NOTE: no class default for ``_ple`` (the PLE entries, an nn.ModuleDict set
    # in __init__): nn.Module keeps submodules in ``_modules`` and reaches them
    # only through ``__getattr__``, which a class attribute of the same name
    # pre-empts -- a ``_ple = {}`` default here made ``self._ple`` read as the
    # empty dict on a REAL net, silently skipping the PLE layer in the training
    # forward. Headless nets read it through getattr with a {} fallback.
    qsa_threshold = None        # longest sequence the QSA layers attend densely

    def __init__(
        self,
        model: nn.Module,
        r: int = 16,
        alpha: float = 16.0,
        target_modules: Optional[Iterable[str]] = None,
        use_rslora: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = True,
        train_embeddings: bool = False,
        train_head: bool = False,
        attn_impl: str = "auto",
        head_vocab_chunk: int = 0,
        modules_to_save_dtype: torch.dtype = torch.float32,
        lora_embed: bool = False,
        lora_head: bool = False,
        offload_activations: bool = False,
        offload_mode: str = "async",
        use_liger: bool = False,
        expert_r: Optional[int] = None,
        lora_dropout: float = 0.0,
        mtp_model: Optional[nn.Module] = None,
        mtp_targets: Optional[Iterable[str]] = None,
        mtp_loss_weight: float = 1.0,
        freeze_trunk: bool = False,
        trainable_tokens: Optional[Iterable[int]] = None,
        trainable_token_init: Optional[dict] = None,
        trainable_tokens_head: str = "auto",
        train_ple: bool = False,
        train_ngram_rows: bool = False,
    ):
        """
        ``train_ple`` / ``train_ngram_rows`` (Qwen3.8-Flash-Next's hashed
        n-gram "Engram" layer, ``PLELayer``): ``train_ple`` fine-tunes the
        layer's three grouped norm weights and its depthwise conv kernel in
        full (fp32 masters, a few hundred k params); its key/value projections
        take an ordinary LoRA through ``target_modules`` (``ple_key_proj``,
        ``ple_value_proj``, or ``ple_proj`` for both). ``train_ngram_rows``
        trains a DELTA on every n-gram table row the training set touches --
        the memory itself -- allocated by :meth:`init_ngram_rows` from the
        tokenized examples before the optimizer is built; rows a batch hashes
        to outside that set stay frozen. See :meth:`ngram_row_parameters`.

        ``trainable_tokens`` (optional): token ids whose EMBEDDING ROWS train
        (PEFT ``trainable_token_indices`` / axolotl's row-sliced
        ``unfrozen_parameters`` on ``embed_tokens``) while the rest of the
        table stays frozen -- the "new vocabulary" stage: repurposed
        ``<unusedN>`` tokens for names a domain needs as single tokens. Only
        ``n x hidden`` fp32 parameters (+ Adam state), not the whole table.
        ``trainable_token_init`` maps a token id to an initial row (``[hidden]``
        tensor, raw table units, before the module's multiplier); ids not in
        it start from the base row. ``trainable_tokens_head``: ``"auto"``
        (the tied model's head columns for those tokens are the SAME trained
        rows, as in HF where lm_head and embed_tokens share one tensor;
        untied: head frozen), ``"tied"`` (force sharing), ``"separate"``
        (own trainable head columns, init from the base head), ``"off"``.
        See :meth:`trainable_token_parameters`.

        ``mtp_model`` (optional): the model's loaded MTP (multi-token

        prediction) head, ``Model.from_config(config, component="mtp")``, to
        train NEXT TO the trunk -- see :meth:`_forward_mtp`. ``mtp_targets``
        are the leaf names adapted inside the head (same vocabulary as
        ``target_modules`` plus ``fc``, the head's input projection; None =
        the default list + ``fc``); the trunk's ``target_modules`` never reach
        into the head and vice versa, so ``target_modules=[]`` with
        ``mtp_targets`` set trains the MTP tensors ALONE. ``mtp_loss_weight``
        scales the head's next-token loss when it is summed with the trunk's.
        ``freeze_trunk`` freezes every trunk-side trainable (per-linear LoRA,
        embed/head adapters) after construction -- the two-stage recipe: load
        a finished trunk adapter with ``load_adapter`` and fit the head to the
        tuned trunk it will draft for, exporting both in one adapter dir.
        """
        super().__init__()
        # Offload the (grad-checkpointed) saved activations to CPU, and/or route
        # RMSNorm + SwiGLU through Liger Triton kernels. Both are CUDA + fp16/bf16
        # memory levers; eager fp32 / CPU / the validate path ignore them (so the
        # correctness gate is unaffected). Liger changes numerics slightly -- run
        # qlora_validate_native.py with --use-liger before trusting a Liger run.
        # offload_mode: "async" (S36: double-buffered side-stream copies,
        # value-exact, overlaps compute) or "sync" (torch save_on_cpu, the S9
        # behavior, kept for A/B and as the retain_graph-safe fallback).
        self.offload_activations = bool(offload_activations)
        assert offload_mode in ("async", "sync"), f"bad offload_mode {offload_mode!r}"
        self.offload_mode = offload_mode
        self._offloader = None  # lazy AsyncActivationOffload (holds pinned pool)
        self.use_liger = bool(use_liger)
        if self.use_liger and _liger_ops() is None:
            raise SystemExit(
                "use_liger=True but liger_kernel is not importable. Install it "
                "(pip install liger-kernel) or drop --use-liger.")
        self.model = model
        self.compute_dtype = compute_dtype
        self.gradient_checkpointing = gradient_checkpointing
        # Attention implementation. "auto": use FlashAttention-2 when the
        # flash_attn package imports AND the run is on CUDA in fp16/bf16 (decided
        # per-forward), else eager. "flash": require it. "eager": never (the
        # reference path; fp32 / CPU / gradcheck always land here).
        self.attn_impl = attn_impl
        _fn = _flash_attn_func()
        if attn_impl == "flash":
            assert _fn is not None, \
                "attn_impl='flash' but the flash_attn package is not importable"
            self._flash_ok = True
        elif attn_impl == "eager":
            self._flash_ok = False
        else:
            self._flash_ok = _fn is not None
        targets_defaulted = target_modules is None
        targets = set(target_modules) if target_modules is not None else set(DEFAULT_TARGET_MODULES)
        self.target_modules = sorted(targets)
        self.r = r
        self.lora_alpha = float(alpha)
        self.use_rslora = use_rslora
        # Rank for ROUTED-expert adapters (expert_gate/up/down_proj targets)
        # when it should differ from the net-wide r. On a many-expert model the
        # per-expert adapters dominate the trainable parameter count, so PEFT's
        # MoE recipe divides the rank by the expert count (rank_pattern); this
        # is that knob. None = same rank as everything else.
        self.expert_r = int(expert_r) if expert_r is not None else None
        # PEFT-style lora_dropout on every per-linear adapter's branch input
        # (incl. routed experts). The embed/head adapters (lora_embed/lora_head
        # and the fully-trained modules_to_save) are NOT dropped -- they're
        # separate whole-module surfaces, not low-rank branches on a linear.
        self.lora_dropout = float(lora_dropout)
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

        # All reach into exllamav3's internal module layout goes through backbone:
        # embedding first, final RMSNorm + LM head last, transformer blocks between.
        self.embed, blocks, self.final_norm, self.lm_head = backbone.split_decoder(model)
        # Optional norm on the token embeddings, between the Embedding and the
        # first block (MuseGlimmer's unweighted embed_norm). None on every arch
        # that doesn't have one -> no-op.
        self.embed_norm_spec = backbone.norm_spec(backbone.embed_norm(model))

        self.blocks = nn.ModuleList()
        self._block_meta = []
        self._block_devices = []   # per-block device (differs under layer-autosplit)
        wrappers: list[DiffLinear] = []
        satisfied_targets: set[str] = set()   # requested names that matched a linear
        self.has_gdn = False
        self.has_shortconv = False
        self.has_dsv4 = False
        self.has_hy4_mla = False
        self.has_moe = False
        # Stream-stack residual (Qwen3.8-Flash-Next): ExpandStreams broadcasts
        # the embedding into hc_mult fp32 streams, every block's sublayer
        # sites mix / inject them (entry.attn_hc_spec / mlp_hc_spec), and the
        # final GatedResidual mixer collapses them before the head. 0 = the
        # ordinary [b, t, d] residual on every other architecture.
        self.hc_mult = backbone.hc_mult(model)
        res = backbone.res_layout(model)
        if res is not None:
            self.res_max_blocks = res["max_blocks"]
            self.layer_plan = res["layer_plan"]
            self.res_output_spec = ink.site_spec(res["output"], backbone.norm_spec)
            self.res_output_device = res["output"].queries.device

        def make_wrap(targets, satisfied_targets):
            def wrap(linear, leaf, aliases=None, r_override=None, use_bias=True):
                # `aliases` (GDN / MoE-expert layers) lets several requested
                # target names select one physical linear (see
                # _GDN_TARGET_ALIASES / _MOE_EXPERT_TARGET_ALIASES; an empty
                # tuple = never targetable); plain layers match on their own
                # leaf name only. `r_override` (MoE routed experts) trains the
                # hit at a different rank than the net-wide r -- PEFT's
                # rank_pattern recipe for many-expert models.
                names = aliases if aliases is not None else (leaf,)
                hit = targets.intersection(names)
                satisfied_targets.update(hit)
                r_eff = (r_override if r_override is not None else r) if hit else 0
                w = DiffLinear(
                    linear,
                    r=r_eff,
                    alpha=alpha,
                    use_rslora=use_rslora,
                    compute_dtype=compute_dtype,
                    dropout=lora_dropout,
                    use_bias=use_bias,
                )
                wrappers.append(w)
                return w
            return wrap

        # The decoder blocks to build entries for: the trunk's, then (when an
        # MTP head is attached) the head's own block(s), which are ordinary
        # TransformerBlocks and get the SAME entry/forward as a trunk block --
        # only their target set and destination lists differ.
        wrap = make_wrap(targets, satisfied_targets)
        plan = [(blk, wrap, self.blocks, self._block_meta, self._block_devices)
                for blk in blocks]
        self.mtp = None
        self.mtp_target_modules: list[str] = []
        self.mtp_loss_weight = float(mtp_loss_weight)
        self._mtp_wrappers: list[DiffLinear] = []
        mtp_targets_defaulted = mtp_targets is None
        if mtp_model is not None:
            mtp_in, mtp_blocks, mtp_final_norm = backbone.mtp_layout(mtp_model)
            mtargets = (set(mtp_targets) if mtp_targets is not None
                        else set(DEFAULT_TARGET_MODULES) | {"fc"})
            mtp_satisfied: set[str] = set()
            mwrap = make_wrap(mtargets, mtp_satisfied)
            self.mtp = nn.Module()
            self.mtp.blocks = nn.ModuleList()
            self._mtp_block_meta: list[dict] = []
            self._mtp_block_devices: list = []
            plan += [(blk, mwrap, self.mtp.blocks, self._mtp_block_meta,
                      self._mtp_block_devices) for blk in mtp_blocks]

        has_mrope = False
        n_trunk_wrappers = 0
        for blk, wrap, out_blocks, out_meta, out_devs in plan:
            n_wrappers_before = len(wrappers)
            backbone.assert_block_supported(blk)

            has_mrope = has_mrope or backbone.attn_has_mrope(blk)
            meta = backbone.block_metadata(blk)
            is_moe = meta.get("mlp_kind", "dense") == "moe"
            if is_moe:
                # MoE block: entry.gates/ups/downs hold the SHARED expert (a
                # dense, always-active GatedMLP -- absent on Qwen3-MoE), so it
                # rides the plain gate/up/down_proj target names like any dense
                # MLP; the routed experts get their own lists below.
                shared = backbone.moe_shared_projections(blk)
                gate_lins, up_lins, down_lins = shared if shared is not None else ([], [], [])
            else:
                gate_lins, up_lins, down_lins = backbone.mlp_projections(blk)
            attn_norm, mlp_norm = backbone.block_norms(blk)
            attn_post, mlp_post = backbone.block_post_norms(blk)        # Gemma sandwich

            # MLP may be sliced across intermediate dim for very wide models;
            # wrap every slice and sum the down-projections (mirrors GatedMLP).
            gates = [wrap(g, "gate_proj") for g in gate_lins]
            ups = [wrap(u, "up_proj") for u in up_lins]
            downs = [wrap(d, "down_proj") for d in down_lins]

            entry = nn.Module()
            entry.is_moe = is_moe
            if is_moe:
                self.has_moe = True
                eg, eu, ed = backbone.moe_expert_projections(blk)
                # One wrapper per routed expert; adapted only via the explicit
                # expert_* target names (see _MOE_EXPERT_TARGET_ALIASES).
                entry.expert_gates = nn.ModuleList(
                    [wrap(g, "gate_proj", _MOE_EXPERT_TARGET_ALIASES["gate_proj"],
                          r_override=self.expert_r) for g in eg])
                entry.expert_ups = nn.ModuleList(
                    [wrap(u, "up_proj", _MOE_EXPERT_TARGET_ALIASES["up_proj"],
                          r_override=self.expert_r) for u in eu])
                entry.expert_downs = nn.ModuleList(
                    [wrap(d, "down_proj", _MOE_EXPERT_TARGET_ALIASES["down_proj"],
                          r_override=self.expert_r) for d in ed])
                # Router + shared-expert gate: frozen projections (aliases=() so
                # no target name can select them), still DiffLinears so the
                # routing weights stay differentiable w.r.t. the hidden state.
                # The router multiplies by the RAW gate weight: every supported
                # routing kernel ignores a Linear bias (DeepSeek-V4's
                # "gate.bias" is the selection bias, read via meta e_score_bias).
                entry.router = wrap(backbone.moe_router_linear(blk), "router_gate", (),
                                    use_bias=False)
                sh_gate = backbone.moe_shared_gate_linear(blk)
                entry.shared_gate = wrap(sh_gate, "shared_gate", ()) if sh_gate is not None else None
                # Gemma4-layout extra norms (None on Qwen-family MoE): router
                # pre-norm (constant_scale = hidden**-0.5 read from the
                # module), routed pre/post norms, shared-expert post norm.
                rp, ep, po, sp = backbone.moe_extra_norms(blk)
                entry.router_pre_spec = backbone.norm_spec(rp)
                entry.routed_pre_spec = backbone.norm_spec(ep)
                entry.routed_post_spec = backbone.norm_spec(po)
                entry.shared_post_spec = backbone.norm_spec(sp)
                # Latent MoE (NemoChonk): the routed experts' input goes
                # through latent_in, their weighted sum through an RMSNorm and
                # latent_out back to the residual width.
                lat_in, lat_out = backbone.moe_latent_projections(blk)
                entry.latent_in = (wrap(lat_in, "latent_in",
                                        _MOE_LATENT_TARGET_ALIASES["latent_in"])
                                   if lat_in is not None else None)
                entry.latent_out = (wrap(lat_out, "latent_out",
                                         _MOE_LATENT_TARGET_ALIASES["latent_out"])
                                    if lat_out is not None else None)
                entry.latent_norm_spec = backbone.norm_spec(backbone.moe_latent_norm(blk))
            # Shortcut-MoE input (NemoChonk): the router and the routed
            # experts read the PRE-attention stream stack through their own
            # reader + pre-norm. None everywhere else.
            alt_hc, alt_norm = backbone.block_alt_site(blk)
            entry.alt_hc_spec = (backbone.wide_residual_spec(alt_hc)
                                 if alt_hc is not None else None)
            entry.alt_norm_spec = backbone.norm_spec(alt_norm)
            # Norm specs (plain dicts read from the modules; see backbone.norm_spec),
            # so the block forward reproduces each arch's exact RMSNorm without
            # reaching into module internals. None means "no such norm here".
            entry.attn_norm_spec = backbone.norm_spec(attn_norm)
            entry.mlp_norm_spec = backbone.norm_spec(mlp_norm)
            entry.attn_post_spec = backbone.norm_spec(attn_post)
            entry.mlp_post_spec = backbone.norm_spec(mlp_post)
            # Hyper-connection sites (Qwen3.8-Flash-Next): replace the pre-norm
            # and the residual add at each sublayer (see _site_in / _site_out).
            # Frozen tables, never targets. None on a pre-norm block.
            attn_hc, mlp_hc = backbone.block_hc_sites(blk)
            entry.attn_hc_spec = backbone.hc_site_spec(attn_hc) if attn_hc is not None else None
            entry.mlp_hc_spec = backbone.hc_site_spec(mlp_hc) if mlp_hc is not None else None
            assert (entry.attn_hc_spec is not None) == (self.hc_mult > 0), \
                f"{getattr(blk, 'key', '?')}: hyper-connection sites and the " \
                f"stream-stack layout (ExpandStreams) must come together"
            if entry.attn_hc_spec is not None:
                assert entry.attn_hc_spec["hc_mult"] == self.hc_mult, \
                    f"{getattr(blk, 'key', '?')}: site hc_mult " \
                    f"{entry.attn_hc_spec['hc_mult']} != model hc_mult {self.hc_mult}"
            if meta["kind"] == "gdn" and meta.get("kda"):
                # KDA layer (GLM-5.3-Flash linear attention): qkv + beta +
                # the low-rank forget gate (f_a/f_b) and output gate (g_a/g_b)
                # + o_proj, all native Linears (see training.gdn, KDA).
                self.has_gdn = True
                qkv_l, b_l, fa_l, fb_l, ga_l, gb_l, o_l = backbone.kda_projections(blk)
                entry.gdn_norm_spec = backbone.gdn_norm_spec(blk)
                entry.qkv_proj = wrap(qkv_l, "qkv_proj", _KDA_TARGET_ALIASES["qkv_proj"])
                entry.b_proj = wrap(b_l, "b_proj", _KDA_TARGET_ALIASES["b_proj"])
                entry.f_a_proj = wrap(fa_l, "f_a_proj", _KDA_TARGET_ALIASES["f_a_proj"])
                entry.f_b_proj = wrap(fb_l, "f_b_proj", _KDA_TARGET_ALIASES["f_b_proj"])
                entry.g_a_proj = wrap(ga_l, "g_a_proj", _KDA_TARGET_ALIASES["g_a_proj"])
                entry.g_b_proj = wrap(gb_l, "g_b_proj", _KDA_TARGET_ALIASES["g_b_proj"])
                entry.o_proj = wrap(o_l, "o_proj", _KDA_TARGET_ALIASES["o_proj"])
                entry.z_proj = entry.a_proj = None
            elif meta["kind"] == "gdn" and meta.get("gdp"):
                # Gated DeltaProduct layer (NemoChonk): separate q/k/v
                # projections, output gate, beta / decay and o_proj, all
                # native Linears (see training.gdn, Gated DeltaProduct).
                self.has_gdn = True
                q_l, k_l, v_l, z_l, b_l, a_l, o_l = backbone.gdp_projections(blk)
                entry.gdn_norm_spec = backbone.gdn_norm_spec(blk)
                entry.q_proj = wrap(q_l, "q_proj", _GDP_TARGET_ALIASES["q_proj"])
                entry.k_proj = wrap(k_l, "k_proj", _GDP_TARGET_ALIASES["k_proj"])
                entry.v_proj = wrap(v_l, "v_proj", _GDP_TARGET_ALIASES["v_proj"])
                entry.z_proj = wrap(z_l, "o_gate_proj", _GDP_TARGET_ALIASES["o_gate_proj"])
                entry.b_proj = wrap(b_l, "beta_proj", _GDP_TARGET_ALIASES["beta_proj"])
                entry.a_proj = wrap(a_l, "decay_proj", _GDP_TARGET_ALIASES["decay_proj"])
                entry.o_proj = wrap(o_l, "o_proj", _GDP_TARGET_ALIASES["o_proj"])
                entry.qkv_proj = None
            elif meta["kind"] == "gdn":
                # GatedDeltaNet layer (Qwen3.5/3.6 linear attention). The five
                # split projections are all native Linears, so LoRA / pissa /
                # quant-aware compose exactly as on softmax layers.
                self.has_gdn = True
                qkv_l, z_l, b_l, a_l, o_l = backbone.gdn_projections(blk)
                entry.gdn_norm_spec = backbone.gdn_norm_spec(blk)
                entry.qkv_proj = wrap(qkv_l, "in_proj_qkv",
                                      _GDN_TARGET_ALIASES["in_proj_qkv"])
                entry.z_proj = wrap(z_l, "in_proj_z",
                                    _GDN_TARGET_ALIASES["in_proj_z"])
                entry.b_proj = wrap(b_l, "in_proj_b",
                                    _GDN_TARGET_ALIASES["in_proj_b"])
                entry.a_proj = wrap(a_l, "in_proj_a",
                                    _GDN_TARGET_ALIASES["in_proj_a"])
                entry.o_proj = wrap(o_l, "out_proj",
                                    _GDN_TARGET_ALIASES["out_proj"])
            elif meta["kind"] == "dsv4":
                # DeepSeek-V4 attention: q_a -> q_norm -> q_b (+ unweighted
                # per-head norm), the shared kv row (wkv -> kv_norm), the
                # grouped low-rank output projection (o_groups wo_a slices ->
                # wo_b), and on CSA/HCA layers the frozen compressor
                # projections. See _dsv4_forward.
                self.has_dsv4 = True
                qa_l, qb_l, wkv_l, woa_ls, wob_l = backbone.dsv4_projections(blk)
                qn, kvn = backbone.dsv4_norms(blk)
                entry.q_a_proj = wrap(qa_l, "wq_a", _DSV4_TARGET_ALIASES["wq_a"])
                entry.q_b_proj = wrap(qb_l, "wq_b", _DSV4_TARGET_ALIASES["wq_b"])
                entry.wkv = wrap(wkv_l, "wkv", _DSV4_TARGET_ALIASES["wkv"])
                entry.wo_a = nn.ModuleList(
                    [wrap(l, "wo_a", _DSV4_TARGET_ALIASES["wo_a"]) for l in woa_ls])
                entry.wo_b = wrap(wob_l, "wo_b", _DSV4_TARGET_ALIASES["wo_b"])
                entry.q_a_norm_spec = backbone.norm_spec(qn)
                entry.kv_norm_spec = backbone.norm_spec(kvn)
                cwkv, cwg = backbone.dsv4_compressor_projections(blk)
                entry.comp_wkv = wrap(cwkv, "compressor_wkv", ()) if cwkv is not None else None
                entry.comp_wgate = wrap(cwg, "compressor_wgate", ()) if cwg is not None else None
                entry.g_proj = None
            elif meta["kind"] == "hy4_mla":
                # Hy4 Flash gated MLA: the NoPE MLA's low-rank q / latent kv
                # projections plus the elementwise sigmoid output gate (its
                # own target name). The RoPE slice, sinks and window / budget
                # are in meta (see _hy4_mla_attention).
                self.has_hy4_mla = True
                qa_l, qb_l, kva_l, o_l = backbone.mla_projections(blk)
                qa_n, kva_n = backbone.mla_norms(blk)
                entry.q_a_proj = (wrap(qa_l, "q_a_proj", _MLA_TARGET_ALIASES["q_a_proj"])
                                  if qa_l is not None else None)
                entry.q_b_proj = wrap(qb_l, "q_b_proj", _MLA_TARGET_ALIASES["q_b_proj"]
                                      if qa_l is not None else ("q_proj",))
                entry.kv_a_proj = wrap(kva_l, "kv_a_proj_with_mqa",
                                       _MLA_TARGET_ALIASES["kv_a_proj_with_mqa"])
                entry.o_proj = wrap(o_l, "o_proj", _MLA_TARGET_ALIASES["o_proj"])
                entry.out_gate = wrap(backbone.mla_out_gate_linear(blk), "linear_gate",
                                      ("linear_gate", "attn_gate_proj"))
                entry.q_a_norm_spec = backbone.norm_spec(qa_n)
                entry.kv_a_norm_spec = backbone.norm_spec(kva_n)
                entry.q_norm_spec = entry.k_norm_spec = entry.v_norm_spec = None
                entry.g_proj = None
            elif meta["kind"] == "mla":
                # MLA layer (GLM-5.3-Flash NoPE MLA): low-rank q path (q_a ->
                # norm -> q_b, or a direct q_proj), the latent kv_a projection
                # + its norm, and o_proj as native Linears; K/V come from the
                # frozen kv_b tables in meta (w_uk / w_uv). See _mla_qkv.
                qa_l, qb_l, kva_l, o_l = backbone.mla_projections(blk)
                qa_n, kva_n = backbone.mla_norms(blk)
                entry.q_a_proj = (wrap(qa_l, "q_a_proj", _MLA_TARGET_ALIASES["q_a_proj"])
                                  if qa_l is not None else None)
                entry.q_b_proj = wrap(qb_l, "q_b_proj", _MLA_TARGET_ALIASES["q_b_proj"]
                                      if qa_l is not None else ("q_proj",))
                entry.kv_a_proj = wrap(kva_l, "kv_a_proj_with_mqa",
                                       _MLA_TARGET_ALIASES["kv_a_proj_with_mqa"])
                entry.o_proj = wrap(o_l, "o_proj", _MLA_TARGET_ALIASES["o_proj"])
                entry.q_a_norm_spec = backbone.norm_spec(qa_n)
                entry.kv_a_norm_spec = backbone.norm_spec(kva_n)
                entry.q_norm_spec = entry.k_norm_spec = entry.v_norm_spec = None
                entry.g_proj = None
            elif meta["kind"] == "inkling":
                # Inkling2 attention inside a block-attention-residual stack
                # (see _inkling_forward): q/k/v/o and the full-width output
                # gate as on any softmax layer; the relative-state projection
                # (its own target name) and the sink logit projection (frozen);
                # clips, convs, bias bank and the two residual sites as frozen
                # specs.
                self.has_inkling = True
                assert self.layer_plan is not None, \
                    f"{getattr(blk, 'key', '?')}: Inkling2 block outside a block-state decoder"
                q_proj, k_proj, v_proj, o_proj = backbone.attn_projections(blk)
                entry.q_proj = wrap(q_proj, "q_proj")
                entry.k_proj = wrap(k_proj, "k_proj")
                entry.v_proj = wrap(v_proj, "v_proj")
                entry.o_proj = wrap(o_proj, "o_proj")
                entry.g_proj = wrap(backbone.attn_gate_linear(blk), "gate_proj",
                                    ("attn_gate_proj",))
                rel_l, sink_l = backbone.inkling_projections(blk)
                entry.rel_proj = wrap(rel_l, "rel_proj", ("rel_proj",))
                entry.sink_proj = wrap(sink_l, "sink_proj", ())
                entry.q_norm_spec = entry.k_norm_spec = None
                entry.v_norm_spec = backbone.norm_spec(backbone.attn_qkv_norms(blk)[2])
                entry.ink = backbone.inkling_spec(blk)
            elif meta["kind"] == "shortconv":
                # ShortConv layer (LFM2 / LFM2-MoE gated causal conv). Two
                # native Linears (in_proj / out_proj), so LoRA / pissa /
                # quant-aware compose exactly as on softmax layers; the
                # depthwise conv tensor itself stays frozen (meta).
                self.has_shortconv = True
                in_l, out_l = backbone.short_conv_projections(blk)
                entry.in_proj = wrap(in_l, "in_proj",
                                     _SHORTCONV_TARGET_ALIASES["in_proj"])
                entry.out_proj = wrap(out_l, "out_proj",
                                      _SHORTCONV_TARGET_ALIASES["out_proj"])
            else:
                q_proj, k_proj, v_proj, o_proj = backbone.attn_projections(blk)
                q_norm, k_norm, v_norm = backbone.attn_qkv_norms(blk)   # Qwen3 / Gemma
                entry.q_norm_spec = backbone.norm_spec(q_norm)
                entry.k_norm_spec = backbone.norm_spec(k_norm)
                entry.v_norm_spec = backbone.norm_spec(v_norm)
                entry.q_proj = wrap(q_proj, "q_proj")
                entry.k_proj = wrap(k_proj, "k_proj")
                # Some Gemma layers reuse K as V (no v_proj); the block forward then
                # takes V from the raw K projection.
                entry.v_proj = wrap(v_proj, "v_proj") if v_proj is not None else None
                # The attention output projection answers to o_proj and, when
                # the checkpoint keys it differently (LFM2's
                # self_attn.out_proj), to its own leaf name as well -- so a
                # target list written in the model's own names works.
                o_leaf = str(getattr(o_proj, "key", "o_proj")).split(".")[-1]
                entry.o_proj = wrap(o_proj, "o_proj",
                                    ("o_proj", o_leaf) if o_leaf != "o_proj" else None)
                # Separate attention output gate linear, two flavours:
                # - AFMoE full-width gate (checkpoint key self_attn.gate_proj).
                #   It answers to the plain gate_proj target -- PEFT's suffix
                #   matching would adapt it under that name too -- and to
                #   attn_gate_proj for adapting it alone.
                # - Spark-X2.5 headwise gate (checkpoint key self_attn.g_proj,
                #   [hidden, nq] fp16 -- 16 outputs on the 4B). It answers to
                #   its own leaf name and attn_gate_proj ONLY: the default
                #   gate_proj target must not attach a rank-r adapter to a
                #   16-wide linear (r > out_features), and PEFT's suffix
                #   matching on gate_proj would not select g_proj either.
                g_lin = backbone.attn_gate_linear(blk)
                if g_lin is None:
                    entry.g_proj = None
                elif meta.get("headwise_gate"):
                    g_leaf = str(getattr(g_lin, "key", "g_proj")).split(".")[-1]
                    entry.g_proj = wrap(g_lin, g_leaf, (g_leaf, "attn_gate_proj"))
                else:
                    entry.g_proj = wrap(g_lin, "gate_proj",
                                        ("gate_proj", "attn_gate_proj"))
            entry.gates = nn.ModuleList(gates)
            entry.ups = nn.ModuleList(ups)
            entry.downs = nn.ModuleList(downs)
            out_blocks.append(entry)
            out_meta.append(meta)
            out_devs.append(backbone.block_device(blk))
            # Tag every linear wrapped for this block with its block index (and
            # which stack it is in), for the per-group LR selection.
            for w in wrappers[n_wrappers_before:]:
                w.block_index = len(out_blocks) - 1
                w.in_mtp = out_blocks is not self.blocks

            if out_blocks is self.blocks:
                n_trunk_wrappers = len(wrappers)   # plan is trunk-then-MTP

        if self.mtp is not None:
            # The head's input layer: two pre-fc norms + the [2d -> d] fc over
            # [embedding | trunk state] (backbone.mtp_layout), then its final
            # norm. The block(s) were built by the loop above. Everything
            # lives on one device: the head is loaded whole, next to the
            # trunk's output device where the final-norm state it consumes
            # is produced.
            nh, ne, fc = backbone.mtp_input_parts(mtp_in)
            self.mtp.fc = mwrap(fc, "fc")
            self.mtp.norm_hidden_spec = backbone.norm_spec(nh)
            self.mtp.norm_embed_spec = backbone.norm_spec(ne)
            self.mtp.final_norm_spec = backbone.norm_spec(mtp_final_norm)
            devs = set(map(str, self._mtp_block_devices))
            devs.add(str(backbone.linear_device(fc)))
            assert len(devs) == 1, \
                f"MTP head modules span devices {sorted(devs)}; load it on one device"
            self._mtp_device = self._mtp_block_devices[0]
            self._mtp_wrappers = wrappers[n_trunk_wrappers:]
            missing = mtargets - mtp_satisfied
            if missing and mtp_targets_defaulted:
                print(f" -- note: default MTP target(s) {sorted(missing)} matched "
                      f"no linear in the MTP head; training the rest.")
                mtargets -= missing
                missing = set()
            if missing:
                raise ValueError(
                    f"mtp_targets {sorted(missing)} matched no linear in the MTP "
                    f"head (available leaves: "
                    f"{sorted({w.key.split('.')[-1] for w in self._mtp_wrappers})})")
            self.mtp_target_modules = sorted(mtargets)

        # PLE layers (Qwen3.8-Flash-Next hashed n-gram injection), keyed by the
        # trunk block they run BEFORE. The key/value projections are native
        # Linears wrapped frozen (aliases=() so no target name can select them:
        # they project a frozen hashed lookup); the n-gram table itself is read
        # through the inference module at forward time (backbone.ple_ngram_embed).
        self._ple_modules = {}          # {block index: inference PLELayer}
        self._ple = nn.ModuleDict()     # {str(block index): entry}
        self.train_ple = bool(train_ple)
        self.train_ngram_rows = bool(train_ngram_rows)
        self._ple_init = {}             # {tensor name: fp32 CPU snapshot} (train_ple stats)
        ple_wrap = make_wrap(targets, satisfied_targets)   # trunk-side (never the MTP wrap)
        for bi, ple_mod in backbone.ple_layout(model).items():
            kp, vp = backbone.ple_projections(ple_mod)
            pe = nn.Module()
            # The projections are selectable by name (an "Engram" LoRA on the
            # key / value projections of the frozen hashed lookup); the fused
            # inference path falls back to the op-by-op form while an adapter
            # sits in their runtime slots (modules/ple.py).
            pe.key_proj = ple_wrap(kp, "ple_key_proj", ("ple_key_proj", "ple_proj"))
            pe.value_proj = ple_wrap(vp, "ple_value_proj", ("ple_value_proj", "ple_proj"))
            pe.spec = backbone.ple_spec(ple_mod)
            pe.device = backbone.linear_device(kp)
            if self.train_ple:
                # Full fp32 masters for the small per-layer tensors; the spec
                # entries the differentiable forward reads become these
                # Parameters, so no forward change is needed.
                pe.ple_params = nn.ParameterDict()
                tensors = backbone.ple_trained_tensors(ple_mod)
                for name, live in tensors.items():
                    self._ple_init[name] = live.detach().float().cpu().clone()
                for nkey, nmod in (("norm_key", ple_mod.norm_key), ("norm_query", ple_mod.norm_query),
                                   ("norm_conv", ple_mod.norm_conv)):
                    if nmod is None:
                        continue
                    w = pe.spec[nkey]["weight"]
                    prm = nn.Parameter(w.detach().float().clone().to(pe.device))
                    pe.ple_params[nmod.tensor_key.replace(".", "/")] = prm
                    pe.spec[nkey]["weight"] = prm
                ck = f"{ple_mod.key}.conv1d.weight"
                if ck in tensors:
                    prm = nn.Parameter(pe.spec["conv_w"].detach().float().clone().to(pe.device))
                    pe.ple_params[ck.replace(".", "/")] = prm
                    pe.spec["conv_w"] = prm
            self._ple[str(bi)] = pe
            self._ple_modules[bi] = ple_mod
        assert not self._ple or self.hc_mult > 0, "PLE layer on a non-stream-stack decoder"
        self.has_ple = bool(self._ple)
        if (self.train_ple or self.train_ngram_rows) and not self.has_ple:
            raise ValueError("train_ple / train_ngram_rows: this model has no PLE (hashed "
                             "n-gram / Engram) layer")
        if self.train_ngram_rows and len(self._ple) != 1:
            raise ValueError(f"train_ngram_rows supports one PLE layer, this model has "
                             f"{len(self._ple)}")
        # Trained n-gram row deltas: allocated by init_ngram_rows() once the
        # tokenized training set is known (the slots are the rows it hashes to).
        self.ngram_uids = None          # [N] int64 CPU, sorted unique table row ids
        self.ngram_rows = None          # [N, head_dim] fp32 Parameter (DELTA on the base row)
        self._ngram_uids_dev = None     # the same ids on the PLE device (slot lookup)
        self._ngram_base_norm = None    # [N] fp32: |base row| of the slots seen so far (0 = unseen)
        self._ngram_pending = None      # (uids, delta) from load_adapter before allocation
        # QSA (Qwen3.8-Flash-Next sparse attention): the native forward is
        # dense, exact up to the smallest indexer threshold over the layers;
        # _forward_trunk refuses longer sequences.
        qsa = [m["qsa_threshold"] for m in self._block_meta
               if m.get("qsa_threshold") is not None]
        self.qsa_threshold = min(qsa) if qsa else None
        if self.qsa_threshold is not None:
            print(f" -- note: sparse-attention (QSA / DSA indexer) layers present; the "
                  f"native forward attends densely, which is exact for sequences up to "
                  f"{self.qsa_threshold} tokens. Longer batches are refused "
                  f"(keep --seq-len <= {self.qsa_threshold}).")

        self._wrappers = wrappers
        if self.has_moe:
            expert_targets = targets.intersection(
                n for names in _MOE_EXPERT_TARGET_ALIASES.values() for n in names)
            if not expert_targets:
                print(" -- note: MoE model; routed experts stay FROZEN (plain "
                      "gate/up/down_proj targets adapt the dense/shared-expert "
                      "paths only). Opt in with --targets ... expert_gate_proj "
                      "expert_up_proj expert_down_proj (consider a small "
                      "--expert-r; one adapter pair per expert per layer).")
            elif self.expert_r is None:
                n_exp = next(m["num_experts"] for m in self._block_meta
                             if m.get("mlp_kind") == "moe")
                print(f" -- note: adapting routed experts at rank {r} "
                      f"({n_exp} experts/layer). If the adapter count is too "
                      f"large, set --expert-r (PEFT's MoE recipe uses "
                      f"~r/num_experts, min 1).")
        # Vision-language plumbing of the TEXT tower (the vision tower itself is
        # a separate frozen component; see training.vision). has_mrope: the
        # attention layers rotate 3-D positions when image tokens are present
        # (text-only input reduces exactly to 1-D RoPE). _deepstack: which
        # decoder blocks are followed by a DeepstackEmbed (Qwen3-VL /
        # Qwen3.5-VL add vision intermediate features at the image positions
        # there). _bidir_mm: image tokens attend bidirectionally within their
        # span (Gemma4). All three are no-ops without an image batch.
        self.has_mrope = has_mrope
        self._deepstack = backbone.deepstack_layout(model)
        self._bidir_mm = backbone.uses_noncausal_mm_spans(model)
        if has_mrope:
            print(" -- note: mRoPE detected (Qwen-VL text tower). Text-only "
                  "batches reduce exactly to 1D NeoX RoPE; image batches "
                  "(--vision) rotate the 3D [t, h, w] positions per band.")
        has_kda = any(m.get("kda") for m in self._block_meta if m.get("kind") == "gdn")
        if self.has_gdn and (_fla_kda_fn() if has_kda else _fla_chunk_fn()) is None:
            print(" -- note: GatedDeltaNet layers present but the fla package "
                  "(flash-linear-attention) is not importable; the delta rule "
                  "will run the sequential torch reference -- correct but slow "
                  "and memory-heavy at long seq-len. pip install "
                  "flash-linear-attention for the chunked Triton kernel.")
        # Final norm slot: an RMSNorm (every ordinary arch) or, on a stream-
        # stack decoder, the combine-less GatedResidual mixer that collapses
        # the streams into the head's [b, t, d] input (no final RMSNorm at all
        # on Qwen3.8-Flash-Next).
        if backbone.is_gated_residual(self.final_norm):
            assert self.hc_mult > 0
            self.final_norm_spec = None
            self.final_mixer_spec = backbone.gated_residual_spec(self.final_norm)
            assert self.final_mixer_spec["inject"] is None, "final mixer with an inject table"
        else:
            self.final_norm_spec = backbone.norm_spec(self.final_norm)
            self.final_mixer_spec = None
        # mHC decoders (DeepSeek-V4 / GLM-5.3-Flash): a HyperHead collapses the
        # stream stack (weighted gate, or GLM's plain mean) in front of the
        # final RMSNorm above. None on every other layout.
        hh = backbone.hyper_head(model)
        self.hyper_head_spec = backbone.hyper_head_spec(hh) if hh is not None else None
        assert (self.hyper_head_spec is None) or (self.hc_mult > 0 and self.final_mixer_spec is None)
        # Wide Residual decoders (NemoChonk): a write-less WideResidual reads
        # the stream stack in front of the final RMSNorm.
        wr = backbone.wide_readout(model)
        self.wide_readout_spec = backbone.wide_residual_spec(wr) if wr is not None else None
        assert (self.wide_readout_spec is None) or (self.hc_mult > 0 and self.final_mixer_spec is None)
        # Final-logit tanh softcapping (Gemma2; 0 = none). Applied by logits(),
        # by the materialized supervised-position loss, and by both fused-CE
        # heads (softcap arg -- the cap is elementwise, so it chunks cleanly).
        self.final_softcap = backbone.head_softcap(self.lm_head)
        # Logit pre-scale (MuseGlimmer's output_multiplier; 1.0 on every other
        # arch). Applied by folding it into the head INPUT at the end of
        # forward() -- see the note there.
        self.head_pre_scale = backbone.head_pre_scale(self.lm_head)
        # Output device = where the final norm + LM head live. Under a single
        # load this is the one decoder device; under layer-autosplit it is the
        # last device in the split (modules[-1].device). The embedding is loaded
        # on CPU (prefer_cpu) regardless.
        self.device = backbone.output_device(self.final_norm)
        self._head_device = backbone.linear_device(self.lm_head)

        # Optional chunked-vocab head loss: reconstruct + matmul the head in
        # vocab-column tiles so the full [hidden, vocab] weight (and its fp32 upcast
        # + [tokens, vocab] logits) is never held at once -- the dominant memory
        # spike on the output device for big vocabs (e.g. Gemma's 262k head). 0 =
        # off (the single-shot fused head). Resolved to None if the head can't slice.
        self.head_vocab_chunk = int(head_vocab_chunk)
        self._head_slice = None
        if self.head_vocab_chunk > 0:
            self._head_slice = backbone.head_weight_slice_closure(self.lm_head)
        # A *trainable* head (train_head/lora_head) forces compute_loss down the
        # materialized supervised-position path (the fused heads are frozen-head
        # only: they emit no weight/LoRA gradient), so --head-vocab-chunk is
        # silently a no-op there. Warn once: on a big-vocab model the [tokens,
        # vocab] spike the chunk flag is meant to avoid is NOT avoided. (Final-
        # logit softcapping alone no longer forces this path -- both fused heads
        # apply the tanh cap in-tile since Session 12.)
        if self.head_vocab_chunk > 0 and (train_head or lora_head):
            print(" -- note: --head-vocab-chunk is ignored when the LM head trains "
                  "(--train-head / --lora-head); the chunked-vocab CE is frozen-head "
                  "only, so compute_loss uses the materialized supervised-position "
                  "head loss. Watch head memory on a big-vocab base.")

        # Sanity: every requested target name actually matched something
        # (directly by leaf name, or via a GDN / MoE alias). When the DEFAULT
        # list was used (no explicit target_modules), unmatched names are
        # dropped with a note instead -- e.g. a pure-MoE model with no shared
        # expert has no plain gate/up/down_proj, and the default should still
        # train its attention without the user hand-picking targets.
        missing = targets - satisfied_targets
        if missing and targets_defaulted:
            print(f" -- note: default target(s) {sorted(missing)} matched no "
                  f"linear on this architecture; training the rest.")
            targets -= missing
            self.target_modules = sorted(targets)
            missing = set()
        if missing:
            raise ValueError(
                f"target_modules {sorted(missing)} matched no linear in the model "
                f"(available leaves: {sorted({w.key.split('.')[-1] for w in wrappers})})"
            )

        # --- optional full-trained input/output embeddings (modules_to_save) ---
        # LoRA normally freezes embed_tokens / lm_head; these flags fully train
        # them (a trainable fp32 copy reconstructed once from the frozen base),
        # PEFT-`modules_to_save` style, and save them alongside the adapter.
        #
        # exllamav3 always loads a *separate* embedding and lm_head, even for a
        # tied model (the tied weight is materialized into both), so we train
        # whichever is requested independently -- no shared-parameter special
        # case. (tie_word_embeddings is recorded in the saved config only as a
        # hint for a downstream merge/re-quantize step.)
        self.train_embeddings = bool(train_embeddings)
        self.train_head = bool(train_head)
        # dtype of the trainable embed/head master copies. fp32 by default; bf16 when
        # the optimizer does bf16 stochastic-rounding updates (CPU-offload path), which
        # keeps the master at bf16 without losing small updates (so the GPU holds a 2-
        # byte param instead of 4, and the CPU-offloaded optimizer halves its master).
        self.modules_to_save_dtype = modules_to_save_dtype
        self.tie_word_embeddings = bool(
            getattr(getattr(model, "config", None), "tie_word_embeddings", False))
        self.embed_weight = None    # [vocab, hidden], trainable, or None
        self.head_weight = None     # [hidden, vocab], trainable, or None
        self._tied_embed_head = False

        # R2-30: align tied train_embeddings / train_head with documented HF
        # semantics: on a tie_word_embeddings base, requesting either
        # --train-embeddings or --train-head trains ONE shared parameter
        # (self.embed_weight) used for BOTH input lookup and LM head projection
        # (unless lora_embed/lora_head explicitly separates one side).
        if (self.tie_word_embeddings and (self.train_embeddings or self.train_head)
                and not (lora_embed or lora_head)):
            w = backbone.embed_weight(self.embed).detach().to(torch.float32)   # [V, d]
            self.embed_weight = nn.Parameter(
                w.clone().to(self._block_devices[0]).to(modules_to_save_dtype))
            self.train_embeddings = True
            self.train_head = True
            self._tied_embed_head = True
        else:
            # The base embedding is often loaded on CPU (prefer_cpu); put the trainable
            # copies on the GPU compute devices so training isn't bottlenecked on a CPU
            # optimizer / matmul. First-block device for the input embedding, head
            # device for the output projection (identical under single-device / DDP).
            # Reconstruct in fp32, then cast to the chosen master dtype.
            if self.train_embeddings:
                w = backbone.embed_weight(self.embed).detach().to(torch.float32)   # [V, d]
                self.embed_weight = nn.Parameter(
                    w.clone().to(self._block_devices[0]).to(modules_to_save_dtype))
            if self.train_head:
                hw = backbone.head_weight_closure(self.lm_head)().detach().to(torch.float32)  # [d, V]
                self.head_weight = nn.Parameter(
                    hw.clone().to(self._head_device).to(modules_to_save_dtype))

        # --- optional LoRA on the embedding / LM head (the low-rank alternative
        # to fully training them above) ---------------------------------------
        # A rank-r *shift* of the whole embedding / head: far cheaper than the full
        # modules_to_save matrices (r*(vocab+hidden) params vs vocab*hidden), trained
        # through ordinary autograd (no custom Function -- correctness rests on the
        # forward formula). Mutually exclusive with the full-train flag for the same
        # module. The frozen base embedding/head stays frozen; only a/b train. fp32
        # masters like the per-linear LoRA. B=0 at init so the adapter is a no-op and
        # training begins from the exact base model.
        self.lora_embed = bool(lora_embed)
        self.lora_head = bool(lora_head)
        if (self.lora_embed or self.lora_head) and r <= 0:
            raise ValueError("lora_embed/lora_head need r > 0")
        if self.lora_embed and self.train_embeddings:
            raise ValueError("lora_embed and train_embeddings both train the embedding; pick one")
        if self.lora_head and self.train_head:
            raise ValueError("lora_head and train_head both train the LM head; pick one")
        denom = (r ** 0.5) if use_rslora else r
        self._module_lora_scale = float(alpha) / float(denom)
        self.embed_lora_a = self.embed_lora_b = None   # a:[vocab,r] (token-indexed), b:[r,hidden]
        self.head_lora_a = self.head_lora_b = None      # a:[hidden,r], b:[r,vocab]
        if self.lora_embed:
            vocab, hid = backbone.embed_weight(self.embed).shape           # [V, d]
            dev = self._block_devices[0]
            self.embed_lora_a = nn.Parameter(torch.empty(vocab, r, dtype=torch.float32, device=dev))
            self.embed_lora_b = nn.Parameter(torch.zeros(r, hid, dtype=torch.float32, device=dev))
            init_lora_a_(self.embed_lora_a, vocab)
        if self.lora_head:
            hid, vocab = self.lm_head.in_features, self.lm_head.out_features   # [d, V]
            dev = self._head_device
            self.head_lora_a = nn.Parameter(torch.empty(hid, r, dtype=torch.float32, device=dev))
            self.head_lora_b = nn.Parameter(torch.zeros(r, vocab, dtype=torch.float32, device=dev))
            init_lora_a_(self.head_lora_a, hid)
            # Same padding rule as the per-linear adapters: the head is an
            # EXL3 Linear with padded widths (a non-multiple-of-128 vocab).
            self._head_lora_real = lora_pad_bounds(self.lm_head, hid, vocab)
            if self._head_lora_real != (hid, vocab):
                zero_lora_padding_(self.head_lora_a, self.head_lora_b,
                                   *self._head_lora_real, count=False)
                register_lora_pad_hooks(self.head_lora_a, self.head_lora_b,
                                        *self._head_lora_real)

        # --- trainable token rows (new-vocabulary stage) -----------------------
        # A small set of embedding ROWS trains while the table stays frozen: the
        # fp32 master is [n, hidden] (plus a [vocab] row map), so a 262k-vocab
        # table costs nothing beyond the n rows. The forward looks the batch up
        # in the frozen table and swaps the trained rows in at the positions
        # whose token is in the set (masked_scatter, differentiable w.r.t. the
        # rows). On a tied model the same rows are the head's columns for those
        # tokens (HF semantics: one shared tensor), so the loss runs through the
        # materialized supervised-position head with those columns replaced.
        self.token_ids = None            # [n] long, sorted unique ids, or None
        self.token_rows = None           # [n, d] fp32 Parameter (embedding rows)
        self.head_token_rows = None      # None | token_rows (tied) | own [n, d] Parameter
        self._token_row_map = None       # [vocab] long: id -> row index, -1 = frozen
        self._token_init_rows = None     # [n, d] fp32 CPU snapshot of the init rows (stats)
        self.trainable_tokens_head = "off"
        if trainable_tokens is not None:
            ids = sorted({int(t) for t in trainable_tokens})
            if not ids:
                raise ValueError("trainable_tokens is empty")
            if self.train_embeddings or self.lora_embed:
                raise ValueError("trainable_tokens and train_embeddings/lora_embed both "
                                 "train the embedding; pick one")
            table = backbone.embed_weight(self.embed)                       # [V, d]
            vocab, hid = table.shape
            if ids[0] < 0 or ids[-1] >= vocab:
                raise ValueError(f"trainable_tokens ids must be in [0, {vocab}); got "
                                 f"{ids[0]}..{ids[-1]}")
            dev = self._block_devices[0]
            self.token_ids = torch.tensor(ids, dtype=torch.long)
            rows = table[self.token_ids.to(table.device)].detach().to(torch.float32).clone()  # [n, d]
            if trainable_token_init:
                for i, tid in enumerate(ids):
                    v = trainable_token_init.get(tid)
                    if v is not None:
                        rows[i] = torch.as_tensor(v, dtype=torch.float32).reshape(hid)
            self._token_init_rows = rows.clone().cpu()
            self.token_rows = nn.Parameter(rows.to(dev))
            row_map = torch.full((vocab,), -1, dtype=torch.long)
            row_map[self.token_ids] = torch.arange(len(ids))
            self._token_row_map = row_map.to(dev)
            mode = trainable_tokens_head
            if mode == "auto":
                mode = "tied" if self.tie_word_embeddings else "off"
            if mode not in ("tied", "separate", "off"):
                raise ValueError(f"bad trainable_tokens_head {trainable_tokens_head!r}")
            if mode != "off" and (self.train_head or self.lora_head):
                raise ValueError("trainable_tokens_head and train_head/lora_head both "
                                 "train the LM head columns; pick one")
            if mode == "tied":
                self.head_token_rows = self.token_rows
            elif mode == "separate":
                hw = backbone.head_weight_closure(self.lm_head)()            # [d, V]
                hid_h = hw.shape[0]
                cols = hw[:, self.token_ids.to(hw.device)].detach().t().to(torch.float32)  # [n, d]
                if trainable_token_init:
                    for i, tid in enumerate(ids):
                        v = trainable_token_init.get(("head", tid))
                        if v is not None:
                            cols[i] = torch.as_tensor(v, dtype=torch.float32).reshape(hid_h)
                self.head_token_rows = nn.Parameter(cols.to(self._head_device))
            self.trainable_tokens_head = mode


        # --- freeze the trunk (MTP-only stage 2) ------------------------------
        # Every trunk-side trainable keeps its VALUE (a resumed trunk adapter
        # still applies in the forward, and save_adapter still exports it) but
        # stops training: requires_grad off, and the parameter accessors below
        # (lora_parameters / param_groups / num_trainable) skip it, so the
        # optimizer, grad clip and the trainable count see only the head.
        # With nothing trainable upstream the trunk forward then runs under
        # no_grad (see forward), which is the whole point: a frozen trunk
        # stores no activations and re-runs no blocks in backward.
        self.freeze_trunk = bool(freeze_trunk)
        if self.freeze_trunk:
            if self.mtp is None:
                raise ValueError("freeze_trunk without an MTP head leaves nothing to train")
            mtp_ids = {id(w) for w in self._mtp_wrappers}
            for w in self._wrappers:
                if w.r > 0 and id(w) not in mtp_ids:
                    w.lora_a.requires_grad_(False)
                    w.lora_b.requires_grad_(False)
            for p in (self.embed_weight, self.head_weight, self.embed_lora_a,
                      self.embed_lora_b, self.head_lora_a, self.head_lora_b,
                      self.token_rows, self.head_token_rows,
                      *self.ple_parameters(), *self.ngram_row_parameters()):
                if p is not None:
                    p.requires_grad_(False)


    def trunk_trainable(self) -> bool:
        """True when anything OUTSIDE the MTP head can receive a gradient: a
        trunk per-linear adapter, or an embed/head trainable. False = the trunk
        is a pure frozen feature extractor for the head (freeze_trunk, or
        target_modules=[] with mtp_targets set), and forward() runs it under
        no_grad."""
        mtp_ids = {id(w) for w in getattr(self, "_mtp_wrappers", [])}
        for w in self._wrappers:
            if w.r > 0 and id(w) not in mtp_ids and w.lora_a.requires_grad:
                return True
        for p in (self.module_lora_parameters() + self.modules_to_save_parameters()
                  + self.trainable_token_parameters() + self.ple_parameters()
                  + self.ngram_row_parameters()):
            if p.requires_grad:
                return True
        return False

    # --- forward -----------------------------------------------------------


    def _norm(self, x: torch.Tensor, spec: dict) -> torch.Tensor:
        # Reproduces RMSNorm.forward_torch exactly for any arch: normalize in fp32,
        # scale by constant_scale, then multiply by (weight + constant_bias). spec
        # comes from backbone.norm_spec; weight None = unweighted (Gemma v-norm).
        # Gemma's (1 + weight) convention is just bias = 1.0 read from the module.
        # Normalize in fp32 for stability, then return in the INPUT dtype (bf16 in
        # a training run, fp32 in the validate/reference path) so the residual
        # stream stays in compute_dtype rather than being silently upcast to fp32.
        # Mirrors HF RMSNorm (fp32 internals, cast back to the activation dtype).
        #
        # Liger fast path (opt-in, CUDA): the fused RMSNorm kernel with fused
        # backward cuts activation memory. Only for the 2D/3D norms (attn/mlp/
        # post/final) -- the 4D per-head q/k/v norm falls through to torch. Requires
        # constant_scale == 1.0 (Liger has no scale param). casting_mode="gemma" =
        # full-fp32 normalize, matching this module's fp32-internal numerics for every
        # arch; offset = constant_bias reproduces Gemma's (1 + weight). fp32 is
        # allowed (the gemma-mode upcasts are no-ops there): pointless for VRAM but
        # required by the parity gate's fp32 math tier, which separates wrong-math
        # from half-precision reassociation noise.
        # An UNWEIGHTED norm (weight None -- MuseGlimmer's embed_norm and qk_norm)
        # has no weight tensor for Liger's kernel to take, and its Function saves
        # W for backward, so it can't run there: those fall through to the torch
        # path below. (Gemma's unweighted v-norm never reached this branch either
        # -- it's the 4D per-head case.)
        if (self.use_liger and x.is_cuda and x.dim() in (2, 3)
                and spec["scale"] == 1.0 and spec["weight"] is not None
                and self.compute_dtype in (torch.float16, torch.bfloat16,
                                           torch.float32)):
            ops = _liger_ops()
            if ops is not None:
                w = spec["weight"]
                if w is not None:
                    # Move the norm weight to x's device (under --parallel split a
                    # block's weights and activations share a card, but the Triton
                    # kernel launches on the *current* CUDA device), keeping the
                    # weight's OWN dtype: casting_mode="gemma" upcasts W to fp32
                    # inside the kernel, so the storage dtype reproduces the torch
                    # path's w.float() exactly for any base (a cast to x.dtype
                    # would round fp16-normed bases when compute is bf16).
                    w = w.to(device=x.device)
                    # The frozen base weight is an inference tensor (the EXL3 model
                    # loads under @torch.inference_mode), and Liger's autograd Function
                    # saves W for backward -- which forbids inference tensors. When the
                    # .to() above already copied (dtype/device change) the result is a
                    # normal tensor; when it was a no-op (weight already in compute
                    # dtype on this card) clone to get one. The torch path below sidesteps
                    # this for free via w.float(). Negligible: w is a [hidden] vector.
                    if w.is_inference():
                        w = w.clone()
                # Triton launches on torch.cuda.current_device(), not x.device, so
                # for a tail block on cuda:1 (split mode) it would otherwise emit a
                # cuda:1 pointer from a cuda:0 launch ("cannot be accessed from
                # Triton (cpu tensor?)"). Pin the launch to x's device.
                with torch.cuda.device(x.device):
                    # in_place=False (6th arg). Liger defaults in_place=True, whose
                    # backward writes dX into the grad-output buffer; under
                    # use_reentrant=False checkpointing + the residual that also consumes
                    # this norm's input that reuse corrupts gradients (forward fine, grad
                    # norm explodes ~1e16). A fresh dX buffer costs one [tokens, hidden]
                    # allocation per norm and fixes it.
                    return ops[0].apply(x, w, spec["eps"], spec["bias"], "gemma", False)
        # fp32 internals for fidelity on half/bf16/fp32 inputs; fp64 inputs
        # stay fp64 -- that path exists only for the fp64 gradchecks (e.g. the
        # Gemma4 MoE norms), where a .float() round-trip would corrupt the
        # double-precision Jacobian. No real training run uses fp64.
        xf = x if x.dtype == torch.float64 else x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True) + spec["eps"]
        xn = xf * torch.rsqrt(var) * spec["scale"]
        w = spec["weight"]
        if w is None:
            return xn.to(x.dtype)
        w = w.to(xf.dtype)
        b = spec["bias"]
        out = xn * (w + b) if b != 0.0 else xn * w
        return out.to(x.dtype)

    def _apply_rope(self, x: torch.Tensor, inv_freq: torch.Tensor, attn_factor: float,
                    position_ids: torch.Tensor, mrope_section=None) -> torch.Tensor:
        # x: [b, t, n_heads, head_dim]. position_ids: [b, t], or [3, b, t] for
        # 3-D mRoPE positions (image+text on a Qwen-VL tower). Rotation math
        # runs in fp32 (position-dependent precision) and the result is cast
        # back to x's dtype, so a bf16 activation stays bf16 instead of being
        # upcast to fp32.
        in_dtype = x.dtype
        rot = 2 * inv_freq.numel()          # rotary_dim; == head_dim for full rotary
        if rot < x.shape[-1]:
            # Partial rotary (Qwen-VL partial_rotary_factor): rotate only the
            # leading `rot` dims of each head, pass the trailing dims through
            # unrotated. exllamav3 builds inv_freq over the rotary slice only
            # (util/rope.py "default"/"mrope" case), so 2*inv_freq.numel() IS the
            # rotary width. The recursive call hits the full-rotary branch below
            # (rot == x_rot.shape[-1]); for full-rotary models rot == head_dim so
            # there is no split and behavior is byte-identical to before.
            x_rot = self._apply_rope(x[..., :rot], inv_freq, attn_factor, position_ids,
                                     mrope_section)
            return torch.cat((x_rot, x[..., rot:]), dim=-1)
        xf = x.float()
        if position_ids.dim() == 3:
            # mRoPE: [3, b, t] (t/h/w) positions. Text tokens carry the same
            # value on all three axes, so a text-only batch reduces to the 1-D
            # rotation below; image tokens spread over the axes and each
            # frequency band picks its axis per mrope_section (the interleaved
            # split RoPE.get_mrope_freqs applies at inference). A block without
            # a section (1-D RoPE arch fed 3-D positions) uses the t axis.
            if mrope_section is not None:
                freqs = vision.mrope_freqs(position_ids, inv_freq, mrope_section)  # [b,t,rot/2]
            else:
                freqs = position_ids[0].float().unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
        else:
            freqs = position_ids.float().unsqueeze(-1) * inv_freq.float().unsqueeze(0).unsqueeze(0)  # [b,t,rot/2]
        emb = torch.cat((freqs, freqs), dim=-1)                  # [b,t,hd]  (NeoX layout)
        cos = (emb.cos() * attn_factor).unsqueeze(2)             # [b,t,1,hd]
        sin = (emb.sin() * attn_factor).unsqueeze(2)
        return (xf * cos + _rotate_half_neox(xf) * sin).to(in_dtype)

    def _attn_bias(self, attention_mask: Optional[torch.Tensor], t: int,
                   device, dtype, window: int = -1,
                   seg_ids: Optional[torch.Tensor] = None,
                   bidir_spans: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Additive attention bias: causal (upper triangle masked) AND, if given, a
        # [b, t] key-padding mask. Assumes right-padding (pads at the end), so no
        # real-token query row is ever fully masked -> softmax can't produce NaN.
        # When window > 0, also mask keys older than the sliding window (query i
        # attends only to j with i - window < j <= i), matching Gemma's local
        # layers; window <= 0 is full causal.
        #
        # seg_ids ([b, t]) is the sample-packing block-diagonal mask: query i may
        # only attend to key j in the SAME document (seg_ids[i] == seg_ids[j]), so
        # packed documents never bleed across boundaries. This is the eager
        # *reference* path (CUDA fp16/bf16 packed runs use flash-varlen instead);
        # at the small t of CPU/fp32/gradcheck/validate the [b,1,t,t] size is fine.
        # Pad positions carry the last real document's seg id (see pack_examples),
        # so a pad query still attends back into a real doc -> never fully masked.
        #
        # bidir_spans ([b, t]; -1 = text, k = image span k) lifts the causal /
        # window masks INSIDE each image span: query i may attend to key j
        # whenever both sit in the same span, in either direction. This is the
        # Gemma4 multimodal rule (inference runs each image span non-causally
        # over itself -- attention_fn's non_causal_spans, built by the arch's
        # _prepare_noncausal_mm_spans); only used when
        # backbone.uses_noncausal_mm_spans says the arch does it.
        neg = float("-inf")
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1)
        blocked = causal[None, None].clone()                     # [1,1,t,t]
        if window and window > 0:
            too_old = torch.tril(torch.ones(t, t, dtype=torch.bool, device=device),
                                 diagonal=-window)
            blocked = blocked | too_old[None, None]
        if bidir_spans is not None:
            sp = bidir_spans.to(device)
            same = (sp[:, :, None] == sp[:, None, :]) & (sp[:, :, None] >= 0)  # [b,t,t]
            blocked = blocked & ~same[:, None]                   # [b,1,t,t]
        bias = torch.zeros(blocked.shape, dtype=dtype, device=device)
        bias = bias.masked_fill(blocked, neg)
        if seg_ids is not None:
            # [b,1,t,t]: True where query i and key j are in different documents.
            # Add -inf there (additive, so it composes with the causal/window
            # masks above); broadcasts the [1,1,t,t] bias up to [b,1,t,t].
            cross = (seg_ids[:, :, None] != seg_ids[:, None, :])[:, None]
            bias = bias + torch.zeros_like(cross, dtype=dtype).masked_fill(cross, neg)
        if attention_mask is not None:
            key_pad = (attention_mask == 0)[:, None, None, :]    # [b,1,1,t]
            bias = bias.masked_fill(key_pad, neg)
            # A sliding window plus right-padding CAN fully mask a row: a pad
            # query more than `window` past its row's last real token sees only
            # pad keys, all masked. Its softmax is NaN, and on the next layer
            # that NaN pad key/value poisons every real query in the row
            # (probs 0 * v NaN = NaN in the matmul) -- the DPO/KTO NaN on
            # Spark-X2.5 (window 512) whenever chosen/rejected lengths differ
            # by more than the window. Let such rows attend to themselves:
            # real queries never see pad keys, so loss-bearing outputs are
            # unchanged.
            dead = torch.isinf(bias).all(dim=-1, keepdim=True)  # [b,1,t,1]
            if bool(dead.any()):
                eye = torch.eye(t, dtype=torch.bool, device=device)
                bias = bias.masked_fill(dead & eye, 0.0)
        return bias

    # --- sublayer sites: pre-norm + residual add, or hyper-connection mix + inject

    def _site_in(self, hidden, entry, site: str):
        """The sublayer's input at ``site`` (``"attn"`` / ``"mlp"``) and the
        site's inject gate. Pre-norm block: ``(norm(hidden), None)``.
        Hyper-connection block (Qwen3.8-Flash-Next; ``hidden`` is the fp32
        ``[b, t, H, d]`` stream stack): the GatedResidual mix -- its
        ``mixed`` output cast to the compute dtype (inference hands the
        sublayer a half copy) and the ``[b, t, H]`` ``post`` gate for
        ``_site_out``."""
        hc = getattr(entry, f"{site}_hc_spec", None)
        if hc is not None:
            if hc.get("kind", "gated") == "wide":
                # Wide Residual (NemoChonk): a static read of the streams, then
                # the block's own pre-norm; the write is all in _site_out.
                normed = self._norm(wide_read(hidden, hc).to(self.compute_dtype),
                                    getattr(entry, f"{site}_norm_spec"))
                return normed, None
            if hc.get("kind", "gated") == "identity":
                # Hy4 identity site: its own pre gate collapses the stack,
                # then the block's pre-norm; the post gate goes to _site_out.
                post, collapsed = identity_hc_mix(hidden, hc)
                normed = self._norm(collapsed.to(self.compute_dtype),
                                    getattr(entry, f"{site}_norm_spec"))
                return normed, post
            if hc.get("kind", "gated") == "mhc":
                # mHC: the Sinkhorn mix collapses the streams, then the
                # block's own pre-norm runs on the collapsed rows (inference
                # mix_norm: collapsed stored half, normed half). post/comb
                # drive the inject in _site_out.
                post, comb, collapsed = mhc_mix(hidden, hc)
                normed = self._norm(collapsed.to(self.compute_dtype),
                                    getattr(entry, f"{site}_norm_spec"))
                return normed, (post, comb)
            post, mixed = gated_residual_mix(hidden, hc)
            return mixed.to(self.compute_dtype), post
        return self._norm(hidden, getattr(entry, f"{site}_norm_spec")), None

    def _site_out(self, hidden, out, entry, site: str, post):
        """The residual update at ``site`` for the sublayer output ``out``:
        the plain add, the Gemma sandwich ``hidden + post_norm(out)``, or the
        hyper-connection inject ``streams + post (x) out``."""
        hc = getattr(entry, f"{site}_hc_spec", None)
        if hc is not None:
            if hc.get("kind", "gated") == "wide":
                return wide_write(hidden, out, hc)
            if hc.get("kind", "gated") == "identity":
                # Hy4: the sublayer output passes its fp32 post-norm before
                # the per-stream write (TransformerBlock: post-norm with
                # out_dtype float, then apply_).
                post_spec = getattr(entry, f"{site}_post_spec", None)
                if post_spec is not None:
                    out = self._norm(out.float(), post_spec)
                return identity_hc_apply(hidden, out, post)
            if hc.get("kind", "gated") == "mhc":
                return mhc_apply(hidden, out, post[0], post[1])
            return gated_residual_apply(hidden, out, post)
        post_spec = getattr(entry, f"{site}_post_spec", None)
        if post_spec is not None:
            return hidden + self._norm(out, post_spec)
        return hidden + out

    def _alt_mlp_input(self, hidden, entry):
        """The shortcut-MoE input (NemoChonk): the PRE-attention stream stack
        read through the block's ``alt_mlp_hc`` reader and normed by
        ``alt_mlp_norm`` -- what the inference block stashes as
        ``params["residual"]`` before the attention write. ``None`` on every
        block without the site."""
        spec = getattr(entry, "alt_hc_spec", None)
        if spec is None:
            return None
        return self._norm(wide_read(hidden, spec).to(self.compute_dtype), entry.alt_norm_spec)

    def _mlp_half(self, meta, entry, hidden, alt=None, input_ids=None):
        """The FFN half of a block on the post-attention ``hidden``: site in,
        dense MLP / MoE, site out. A mixer-only block (NemoChonk) returns
        ``hidden`` unchanged. ``alt`` is ``_alt_mlp_input``'s result, taken
        BEFORE the attention write."""
        if meta.get("mlp_kind") == "none":
            return hidden
        _split_thr = int(os.environ.get("EXL3_SPLIT_MLP_CKPT_TOKENS", "130000"))
        if (
            torch.is_grad_enabled()
            and _split_thr > 0
            and hidden.dim() >= 2
            and hidden.shape[1] >= _split_thr
        ):
            def _mlp_inner(_h, _alt=None):
                _n2, _p2 = self._site_in(_h, entry, "mlp")
                _res = _alt if _alt is not None else (_h if _h.dim() == 3 else None)
                _mo = self._mlp_out(meta, entry, _n2, residual=_res, input_ids=input_ids)
                del _n2, _res, _alt
                return self._site_out(_h, _mo, entry, "mlp", _p2)
            _sync = getattr(self, "_sync_offloader", None)
            if _sync is not None and self.offload_activations and self.offload_mode == "sync":
                _dummy = torch.zeros(1, device=hidden.device, requires_grad=True)
                return _OffloadedCheckpointFn.apply(_sync, _mlp_inner, hidden, alt, _dummy)
            if alt is not None:
                return torch.utils.checkpoint.checkpoint(
                    _mlp_inner, hidden, alt, use_reentrant=False,
                )
            return torch.utils.checkpoint.checkpoint(
                lambda _h: _mlp_inner(_h, None), hidden, use_reentrant=False,
            )
        normed2, post2 = self._site_in(hidden, entry, "mlp")
        residual = alt if alt is not None else (hidden if hidden.dim() == 3 else None)
        mlp_out = self._mlp_out(meta, entry, normed2, residual=residual, input_ids=input_ids)
        del normed2, residual, alt
        return self._site_out(hidden, mlp_out, entry, "mlp", post2)

    def _block_forward(self, meta, entry, hidden, position_ids, attn_bias,
                       attn_mode="eager", pack=None):
        bsz, t = hidden.shape[:2]
        nq, nkv, hd = meta["num_q_heads"], meta["num_kv_heads"], meta["head_dim"]

        # --- attention ---
        # Projections already run in compute_dtype (the QLoRA linear casts input and
        # reconstructs the frozen weight in compute_dtype), so q/k/v come out bf16 in
        # a training run / fp32 in the validate path -- DON'T upcast them to fp32 here
        # (that is what doubled the activation footprint). Per-head norm and RoPE
        # below keep their internals in fp32 but return in this dtype.
        hd_v = meta.get("v_head_dim", hd)   # MLA: value head dim may differ from q/k
        normed, post = self._site_in(hidden, entry, "attn")
        if meta.get("kind") == "mla":
            q, k, v = self._mla_qkv(meta, entry, normed, bsz, t)
            out_gate = head_gate = None
        elif meta.get("interleaved_gate"):
            # Qwen3.5 gated attention: q_proj emits [q | gate] interleaved per
            # head ([..., nq, 2*hd]); the gate multiplies the attention output
            # (sigmoid) before o_proj. Split exactly as the inference
            # project_qkv does (chunk on the per-head 2*hd slice).
            qg = entry.q_proj(normed).view(bsz, t, nq, 2 * hd)
            q, out_gate = torch.chunk(qg, 2, dim=-1)             # [b,t,nq,hd] each
            out_gate = out_gate.reshape(bsz, t, nq * hd)
        elif meta.get("full_gate"):
            # AFMoE gated attention: the gate comes from its own full-width
            # linear on the block input; the sigmoid multiply below is the
            # same as the interleaved case (inference: g = g_proj(x), then
            # ext.mul_sigmoid_(o, g) on the flattened context before o_proj).
            q = entry.q_proj(normed).view(bsz, t, nq, hd)
            out_gate = entry.g_proj(normed)                      # [b,t,nq*hd]
        else:
            q = entry.q_proj(normed).view(bsz, t, nq, hd)
            out_gate = None
        if meta.get("kind") != "mla":
            # Spark-X2.5 headwise gate: one scalar per q head from its own linear
            # on the block input; applied per head to the context below (inference:
            # g = g_proj(x), then ext.mul_sigmoid_broadcast_(o, g) on the
            # [b, t, nq, hd] context before the flatten + o_proj).
            head_gate = entry.g_proj(normed) if meta.get("headwise_gate") else None  # [b,t,nq]
            k = entry.k_proj(normed).view(bsz, t, nkv, hd)
            # use_k_as_v: V is the raw K projection (taken before k-norm/RoPE).
            v = k if entry.v_proj is None else entry.v_proj(normed).view(bsz, t, nkv, hd)

            # Per-head q/k/v RMSNorm, applied to the raw projections before RoPE
            # (Qwen3: q/k; Gemma: q/k/v unweighted). No-ops when the spec is None.
            if entry.q_norm_spec is not None:
                q = self._norm(q, entry.q_norm_spec)
            if entry.k_norm_spec is not None:
                k = self._norm(k, entry.k_norm_spec)
            if entry.v_norm_spec is not None:
                v = self._norm(v, entry.v_norm_spec)

        # NoPE layers (AFMoE full-attention layers) carry no RoPE table at all
        # -- skip the rotation exactly as the inference forward's `if self.rope:`.
        if meta["inv_freq"] is not None:
            sec = meta.get("mrope_section")
            q = self._apply_rope(q, meta["inv_freq"], meta["attn_factor"], position_ids, sec)
            k = self._apply_rope(k, meta["inv_freq"], meta["attn_factor"], position_ids, sec)

        dsa_idx = meta.get("dsa_indexer")
        if dsa_idx is not None and t > int(dsa_idx.sparse_threshold()):
            # NemoChonk token-level NoPE DSA sparse attention: exact frozen
            # Lightning Indexer selection + O(T * token_budget) differentiable
            # gathered-KV attention (Triton on CUDA, chunked torch on CPU/fp64).
            assert pack is None, (
                "sample packing is not supported with DSAIndexer sparse attention"
            )
            indices = dsa_sparse.select_dsa_indices(dsa_idx, normed)
            o = dsa_sparse.dsa_sparse_attend(
                q.to(self.compute_dtype),
                k.to(self.compute_dtype),
                v.to(self.compute_dtype),
                indices,
                float(meta["sm_scale"]),
            )                                                   # [b, t, nq, hd_v]
            del indices
            ctx = o.reshape(bsz, t, nq * hd_v)
            del o
        elif attn_mode == "flash":
            # FlashAttention-2 (autograd-capable upstream flash_attn): O(t) memory,
            # never materializes the [b, nq, t, t] score matrix. Takes [b, t, nh, hd]
            # (no transpose), handles GQA (nkv < nq) and the causal / sliding-window
            # mask and softcap via flags -- so the eager [t, t] bias is not built at
            # all. Right-padding (collate) means a real-token query never attends to
            # trailing pad keys under `causal`, matching the eager mask for every
            # loss-bearing position. FA2 supports head_dim <= 256; larger heads take
            # the SDPA branch. Runs in compute_dtype (fp16/bf16).
            if pack is not None:
                # Sample packing: flatten the batch's non-pad tokens into one
                # [total, nh, hd] stream and run variable-length flash, isolating
                # documents by cu_seqlens with NO [t,t] mask (the O(t) packing
                # primitive). RoPE was applied above with per-document position
                # resets; here we just gather, attend and scatter back.
                # keep / cu_seqlens are built on the first block's device; under a
                # layer-autosplit load this block may be on another card, so localize.
                keep = pack["keep"].to(hidden.device)           # [b, t] bool, non-pad
                cu = pack["cu_seqlens"].to(hidden.device)
                of = backbone.attn_varlen(
                    q.to(self.compute_dtype)[keep],             # [total, nq, hd]
                    k.to(self.compute_dtype)[keep],             # [total, nkv, hd]
                    v.to(self.compute_dtype)[keep],
                    cu, pack["max_seqlen"],
                    meta["sm_scale"], window=meta["sliding_window"],
                    softcap=float(meta["softcap"] or 0.0),
                )                                               # [total, nq, hd]
                o = q.new_zeros(bsz, t, nq, hd_v, dtype=of.dtype)
                o[keep] = of
                ctx = o.reshape(bsz, t, nq * hd_v)
            else:
                window = meta["sliding_window"]
                ws = (window - 1, 0) if window and window > 0 else (-1, -1)
                o = _flash_attn_func()(
                    q.to(self.compute_dtype), k.to(self.compute_dtype), v.to(self.compute_dtype),
                    softmax_scale=meta["sm_scale"], causal=True,
                    window_size=ws, softcap=float(meta["softcap"] or 0.0),
                )                                               # [b, t, nq, hd_v]
                ctx = o.reshape(bsz, t, nq * hd_v)
        elif attn_mode == "sdpa":
            # head_dim > 256 (Gemma global layers): FA2 can't (caps at 256), and
            # torch's mem-efficient / flash SDPA backends ALSO cap at head_dim 256 --
            # so at this head dim SDPA can only pick the MATH backend, which
            # materializes the [nq, L, L] score matrix in fp32 (it upcasts regardless
            # of input dtype). This is the same O(t^2) math HF/Axolotl run on these
            # layers too. (An earlier comment here claimed the mem-efficient backend
            # could be kept "eligible" by hand-expanding GQA and dropping the mask --
            # that premise was wrong; see the Session 8 correction in the handoff doc.)
            # We bound the spike by running PER DOCUMENT under packing with is_causal,
            # so the score matrix scales with the longest *document*, not the full
            # packed block. The hand repeat_interleave of K/V to nq heads below is now
            # pure overhead (the math backend handles GQA via enable_gqa) and should be
            # dropped in the query-tiled rewrite -- left as-is here to avoid an
            # untested change to the attention path. The real O(t) fix for this head
            # dim is query-tiled attention (module header / handoff doc) -- not built.
            # Non-packed: one full is_causal pass.
            cd = self.compute_dtype
            rep = nq // nkv
            if pack is not None:
                keep = pack["keep"].to(hidden.device)           # [b, t] bool
                cu = pack["cu_seqlens"].to(hidden.device)       # [num_docs + 1]
                qf = q[keep].to(cd)                             # [total, nq, hd]
                kf = k[keep].to(cd)                             # [total, nkv, hd]
                vf = v[keep].to(cd)
                if rep > 1:                                     # expand GQA -> nq heads
                    kf = kf.repeat_interleave(rep, dim=1)
                    vf = vf.repeat_interleave(rep, dim=1)
                of = qf.new_zeros(qf.shape[0], nq, hd_v)
                cul = cu.tolist()
                for s, e in zip(cul[:-1], cul[1:]):
                    # [1, nq, L, hd] for SDPA; isolate this document.
                    od = F.scaled_dot_product_attention(
                        qf[s:e].transpose(0, 1).unsqueeze(0),
                        kf[s:e].transpose(0, 1).unsqueeze(0),
                        vf[s:e].transpose(0, 1).unsqueeze(0),
                        is_causal=True, scale=meta["sm_scale"],
                    )                                           # [1, nq, L, hd]
                    of[s:e] = od.squeeze(0).transpose(0, 1)
                o = q.new_zeros(bsz, t, nq, hd_v, dtype=of.dtype)
                o[keep] = of
                ctx = o.reshape(bsz, t, nq * hd_v)
            else:
                qh = q.transpose(1, 2).to(cd)
                kh = k.transpose(1, 2).to(cd)
                vh = v.transpose(1, 2).to(cd)
                if rep > 1:
                    kh = kh.repeat_interleave(rep, dim=1)
                    vh = vh.repeat_interleave(rep, dim=1)
                o = F.scaled_dot_product_attention(
                    qh, kh, vh, is_causal=True, scale=meta["sm_scale"],
                )                                               # [b, nq, t, hd_v]
                ctx = o.transpose(1, 2).reshape(bsz, t, nq * hd_v)
        else:
            # Eager reference (validate / CPU / fp32 / gradcheck): materializes the
            # [b, nq, t, t] scores. Keep the score+softmax math in fp32 for fidelity
            # regardless of the activation dtype, then return ctx in compute_dtype.
            q = q.transpose(1, 2).float()
            k = k.transpose(1, 2).float()
            v = v.transpose(1, 2).float()
            if nq != nkv:                                       # GQA: expand KV groups
                rep = nq // nkv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)

            scores = torch.matmul(q, k.transpose(-1, -2)) * meta["sm_scale"]  # [b,nq,t,t]
            softcap = meta["softcap"]
            if softcap:                                         # tanh logit softcap (Gemma2)
                scores = softcap * torch.tanh(scores / softcap)
            scores = scores + attn_bias.to(scores.dtype)
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v)                        # [b,nq,t,hd_v]
            ctx = ctx.transpose(1, 2).reshape(bsz, t, nq * hd_v)  # fp32 reference result
        # Output gate (Qwen3.5 interleaved / AFMoE full-width g_proj):
        # o *= sigmoid(gate), applied to the flattened context exactly as the
        # inference mul_sigmoid_ does, before o_proj. sigmoid in fp32 for
        # fidelity, back to ctx dtype.
        if out_gate is not None:
            ctx = ctx * torch.sigmoid(out_gate.float()).to(ctx.dtype)
        # Headwise gate (Spark-X2.5): sigmoid(gate) per head, broadcast over
        # head_dim -- the same multiply the inference mul_sigmoid_broadcast_
        # kernel does on the [b, t, nq, hd] context. sigmoid in fp32, back to
        # ctx dtype.
        if head_gate is not None:
            hg = torch.sigmoid(head_gate.float()).to(ctx.dtype)      # [b,t,nq]
            ctx = (ctx.reshape(bsz, t, nq, hd_v) * hg.unsqueeze(-1)).reshape(bsz, t, nq * hd_v)
        # o_proj re-casts its input to compute_dtype and outputs in it, so attn_out is
        # bf16 in a training run regardless of ctx's dtype -- no fp32 upcast of the
        # residual stream here (that is what the old `.float()` was costing).
        attn_out = entry.o_proj(ctx)
        del q, k, v, ctx, normed, out_gate, head_gate
        alt = self._alt_mlp_input(hidden, entry)    # pre-attention (NemoChonk shortcut MoE)
        # Sandwich post-norm (Gemma): x = x + post_norm(attn_out). Plain pre-norm
        # archs have no post-norm -> straight residual add. Hyper-connection
        # block: the per-stream inject (_site_out).
        hidden = self._site_out(hidden, attn_out, entry, "attn", post)
        del attn_out, post

        # --- gated MLP (SwiGLU / GeGLU) / MoE ---
        # `hidden` here is the post-attention residual stream -- exactly what
        # the inference TransformerBlock stashes as params["residual"] for the
        # Gemma4 MoE's alt residual channel (a [b, t, d] residual; on a Wide
        # Residual stack the shortcut MoE reads `alt` instead).
        hidden = self._mlp_half(meta, entry, hidden, alt)
        del alt

        # Gemma's learned per-layer scalar on the whole residual stream (block end).
        # None for plain archs -> no-op. Compounds over layers, so omitting it on
        # Gemma produces garbage even though each block is individually close.
        ls = meta.get("layer_scalar")
        if ls is not None:
            # Cast the result back to hidden's dtype: a fp32 layer_scalar tensor would
            # otherwise promote the whole bf16 residual to fp32 at every block end.
            hidden = (hidden * ls).to(hidden.dtype)
        return hidden

    def _mla_qkv(self, meta, entry, normed, bsz, t):
        """MLA projections (GLM-5.3-Flash NoPE MLA) in the UNABSORBED form:
        q = q_b(norm(q_a(x))) (or a direct q_proj); the normalized latent
        c = kv_a_layernorm(kv_a(x)[:, :D_c]); K = c @ W_UK, V = c @ W_UV per
        head from the module's flat kv_b tables. Returns q [b,t,H,qk_hd],
        k [b,t,H,nope], v [b,t,H,v_hd] in the activation dtype. Inference
        attends in absorbed form (scores through W_UK folded into q); the
        scores and output are the same quantity, computed here explicitly.
        NoPE only: no rope slice, no rotation (asserted at construction)."""
        H, D_c = meta["num_q_heads"], meta["kv_lora_rank"]
        nope, hd_v = meta["qk_nope_head_dim"], meta["v_head_dim"]
        if entry.q_a_proj is not None:
            q = entry.q_b_proj(self._norm(entry.q_a_proj(normed), entry.q_a_norm_spec))
        else:
            q = entry.q_b_proj(normed)
        q = q.view(bsz, t, H, meta["head_dim"])
        ckv = entry.kv_a_proj(normed)                       # [b, t, D_c (+ rope)]
        c = self._norm(ckv[..., :D_c], entry.kv_a_norm_spec)
        w_uk = meta["w_uk"].to(device=c.device, dtype=c.dtype)   # [D_c, H*nope]
        w_uv = meta["w_uv"].to(device=c.device, dtype=c.dtype)   # [D_c, H*v]
        k = (c @ w_uk).view(bsz, t, H, nope)
        v = (c @ w_uv).view(bsz, t, H, hd_v)
        return q, k, v

    def _hy4_mla_forward(self, meta, entry, hidden, position_ids, attention_mask, input_ids):
        """One Hy4 Flash decoder block: identity-site gated MLA, then the
        identity-site FFN half (dense / latent MoE)."""
        normed, post = self._site_in(hidden, entry, "attn")
        attn_out = self._hy4_mla_attention(meta, entry, normed, position_ids, attention_mask)
        hidden = self._site_out(hidden, attn_out, entry, "attn", post)
        return self._mlp_half(meta, entry, hidden, input_ids=input_ids)

    def _hy4_mla_attention(self, meta, entry, normed, position_ids, attention_mask=None):
        """Hy4 Flash gated MLA on its normed input ``[b, t, d]`` -> ``[b, t,
        d]``, dense and differentiable (``MLAttention._attend`` on a
        cache-less causal chunk). Per head ``h``::

            q      = q_b(norm(q_a(x)))               split [nope | rope], rope slice GPT-J rotated
            c      = kv_a_layernorm(kv_a(x)[:, :D_c])        the shared latent
            k_pe   = kv_a(x)[:, D_c:]                        one rope key for all heads, rotated
            score  = ((c @ W_UK)_h . q_nope + k_pe . q_pe) * sm_scale
            probs  = softmax over [visible keys ++ sink_h]   sink logit unscaled, its column dropped
            o_h    = probs @ (c @ W_UV)_h
            out    = o_proj(o * sigmoid(linear_gate(x)))

        Visible keys of row ``i``: ``[i - window + 1, i]`` on a sliding layer
        (query-inclusive), the whole prefix on an indexed layer -- exact while
        the sequence stays within the indexer's ``index_topk`` budget, which
        the trunk enforces (``qsa_threshold``). Eager fp32 scores: no flash
        kernel takes a sink logit. Right-padding only; no packing.
        (Formula after Marcoen Hirschberg's Hy4 Flash patch.)"""
        bsz, t = normed.shape[:2]
        H, D_c = meta["num_q_heads"], meta["kv_lora_rank"]
        nope, rd, hd_v = meta["qk_nope_head_dim"], meta["qk_rope_head_dim"], meta["v_head_dim"]
        dev = normed.device
        pos = (position_ids if position_ids.dim() == 2 else position_ids[0]).to(dev)
        inv_freq = meta["inv_freq"].to(dev).float() * float(meta.get("attn_factor", 1.0))

        if entry.q_a_proj is not None:
            q = entry.q_b_proj(self._norm(entry.q_a_proj(normed), entry.q_a_norm_spec))
        else:
            q = entry.q_b_proj(normed)
        q = self._rope_gptj_trailing(q.view(bsz, t, H, nope + rd), inv_freq, pos, rd)
        ckv = entry.kv_a_proj(normed)                                   # [b, t, D_c + rd]
        c = self._norm(ckv[..., :D_c], entry.kv_a_norm_spec)
        k_pe = self._rope_gptj_trailing(ckv[..., D_c:].reshape(bsz, t, 1, rd), inv_freq, pos, rd)

        cf = c.float()
        k_nope = (cf @ meta["w_uk"].to(device=dev, dtype=torch.float32)).view(bsz, t, H, nope)
        v = (cf @ meta["w_uv"].to(device=dev, dtype=torch.float32)).view(bsz, t, H, hd_v)
        qf = q.float().transpose(1, 2)                                  # [b, H, t, nope + rd]
        scores = torch.matmul(qf[..., :nope], k_nope.permute(0, 2, 3, 1))           # [b, H, t, t]
        scores = scores + torch.matmul(qf[..., nope:], k_pe.float().permute(0, 2, 3, 1))
        scores = scores * float(meta["sm_scale"])

        i = torch.arange(t, device=dev).unsqueeze(1)
        j = torch.arange(t, device=dev).unsqueeze(0)
        allow = j <= i
        win = int(meta.get("sliding_window", -1))
        if win > 0:
            allow = allow & ((i - j) < win)
        allow = allow.unsqueeze(0).expand(bsz, t, t)
        if attention_mask is not None:
            allow = allow & attention_mask.to(dev).bool().unsqueeze(1)   # pad keys hidden
        scores = scores.masked_fill(~allow.unsqueeze(1), float("-inf"))
        sink = meta["sinks"].to(device=dev, dtype=scores.dtype).view(1, H, 1, 1).expand(bsz, H, t, 1)
        probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
        o = torch.matmul(probs, v.transpose(1, 2))                      # [b, H, t, v]
        o = o.transpose(1, 2).reshape(bsz, t, H * hd_v)
        o = o * torch.sigmoid(entry.out_gate(normed).float())
        return entry.o_proj(o.to(self.compute_dtype))

    def _mlp_out(self, meta, entry, normed2, residual=None, input_ids=None):
        # MLP half of a block, shared by the softmax-attention and
        # GatedDeltaNet block forwards: dense gated MLP, or the block-sparse
        # mixture of experts (meta["mlp_kind"] == "moe"). ``residual`` is the
        # RAW post-attention residual stream, needed only by the Gemma4 MoE
        # layout (alt_residual_channel routes from it); dense MLPs ignore it.
        # ``input_ids`` feed the DeepSeek-V4 hash-MoE router only.
        if meta.get("mlp_kind", "dense") == "moe":
            return self._moe_out(meta, entry, normed2, residual, input_ids=input_ids)
        if not meta.get("gated", True):
            return self._ungated_mlp(entry.ups, entry.downs, meta["activation"], normed2,
                                     act_limit=meta.get("act_limit", 0.0))
        return self._gated_mlp(entry.gates, entry.ups, entry.downs,
                               meta["activation"], normed2,
                               act_limit=meta.get("act_limit", 0.0))

    @staticmethod
    def _gated_act(act, g, u, act_limit):
        """``act(g) * u``, with the clamped form ``min(act(g), L) * clamp(u, -L,
        L)`` when ``act_limit`` L > 0 (DeepSeek-V4 / GLM-5.3-Flash
        swiglu_limit). The clamp order follows exllamav3's inference
        ``act_mul`` kernel (activation first, then ``min`` on its output; the
        HF reference clamps the gate before SiLU, which differs by < 5e-4 only
        where g > L -- the inference kernel is the oracle the validate gate
        compares against)."""
        a = act(g)
        if act_limit:
            a = a.clamp(max=act_limit)
            u = u.clamp(-act_limit, act_limit)
        return a * u

    @staticmethod
    def _ungated_act(activation, u, act_limit):
        """Activation of an ungated FFN. ``clamped_relu2`` (NemoChonk):
        ``relu(c * tanh(u / c))^2`` in fp32, back in ``u``'s dtype -- the
        inference ``_clamped_relu2`` kernel / ``MLP.activation_fn_call``."""
        assert activation == "clamped_relu2", f"unsupported ungated activation {activation!r}"
        c = float(act_limit) if act_limit else 16.0
        uf = u if u.dtype == torch.float64 else u.float()
        return torch.square(F.relu(c * torch.tanh(uf / c))).to(u.dtype)

    def _ungated_mlp(self, ups, downs, activation, x, act_limit=0.0):
        # Ungated FFN (NemoChonk dense FFN / shared expert): down(act(up(x))),
        # summed over intermediate-dim slices like the gated form.
        # Long-sequence VRAM guard: chunk along tokens under checkpoint when
        # T > EXL3_MLP_CKPT_TOKENS (default 8192) so intermediate_size=12288
        # fp32 clamped_relu2 activations stay ~1.5 GiB instead of 16-43 GiB.
        _mlp_chunk = int(os.environ.get("EXL3_MLP_CKPT_TOKENS", "8192"))
        if _mlp_chunk > 0:
            _seq_dim = 1 if x.dim() == 3 else 0
            _n = x.shape[_seq_dim]
            if _n > _mlp_chunk:
                _grad = torch.is_grad_enabled()
                _chunks = []
                for _xc in torch.split(x, _mlp_chunk, dim=_seq_dim):
                    def _run_c(_xin):
                        _o = None
                        for _up, _down in zip(ups, downs):
                            _d = _down(self._ungated_act(activation, _up(_xin), act_limit))
                            _o = _d if _o is None else _o + _d
                        return _o
                    if _grad:
                        _chunks.append(torch.utils.checkpoint.checkpoint(
                            _run_c, _xc, use_reentrant=False))
                    else:
                        _chunks.append(_run_c(_xc))
                return torch.cat(_chunks, dim=_seq_dim)
        out = None
        for up, down in zip(ups, downs):
            d = down(self._ungated_act(activation, up(x), act_limit))
            out = d if out is None else out + d
        return out

    def _gated_mlp(self, gates, ups, downs, activation, x, act_limit=0.0):
        # Gated MLP (SwiGLU / GeGLU) over the already-normed input. The MLP may
        # be sliced across the intermediate dim (very wide models) -- sum the
        # downs. Also runs a MoE block's shared expert (its slices, its
        # activation). act_limit: the clamped gated activation (see _gated_act).
        is_silu = activation == "silu"
        act = F.silu if is_silu else (lambda z: F.gelu(z, approximate="tanh"))
        # Liger fused SiLU*mul (CUDA, silu only -- GeGLU stays torch): fuses the
        # activation+multiply into one kernel, saving an intermediate. fp32 is
        # allowed for the parity gate's math tier (see _norm). Not with a
        # clamp (act_limit): that path is the plain torch one below.
        liger_silu = (self.use_liger and is_silu and x.is_cuda and not act_limit
                      and self.compute_dtype in (torch.float16, torch.bfloat16,
                                                 torch.float32))
        liger_ops = _liger_ops() if liger_silu else None
        mlp_out = None
        for gate, up, down in zip(gates, ups, downs):
            if liger_ops is not None:
                # Pin the Triton launch to the block's device (split mode: a tail
                # block on cuda:1 while current_device is cuda:0 would otherwise
                # fault on an inaccessible pointer). See _norm for the full note.
                with torch.cuda.device(x.device):
                    a = liger_ops[1].apply(gate(x), up(x))       # silu(gate)*up
            else:
                a = self._gated_act(act, gate(x), up(x), act_limit)
            d = down(a)                                          # compute_dtype (no fp32 upcast)
            mlp_out = d if mlp_out is None else mlp_out + d
        return mlp_out

    # Stacked routed-expert path (training.expert_bank). The trainers' --expert-loop
    # and EXL3_TRAIN_EXPERT_BANK=0 keep the per-expert loop.
    expert_bank_enabled = os.environ.get("EXL3_TRAIN_EXPERT_BANK", "1") != "0"

    def _expert_banks(self, entry):
        """The layer's ``(gate, up, down)`` ``ExpertBank`` triple, built on
        first use and kept on the entry, or ``None`` when the stacked path is
        off or the layer's experts cannot stack."""
        if not self.expert_bank_enabled:
            return None
        banks = getattr(entry, "_expert_bank_triple", None)
        if banks is None:
            groups = [entry.expert_ups, entry.expert_downs]
            if len(entry.expert_gates):
                groups.insert(0, entry.expert_gates)
            built = [build_bank(ws) for ws in groups]
            if all(b is not None for b in built):
                # Ungated experts (NemoChonk) have no gate bank.
                banks = tuple(built) if len(built) == 3 else (None, *built)
            else:
                banks = False
            entry._expert_bank_triple = banks
        return banks or None

    def _moe_out(self, meta, entry, normed2, residual=None, input_ids=None):
        """Block-sparse mixture of experts (BlockSparseMLP -- Qwen3-MoE /
        Qwen3.5-MoE / Gemma4 MoE / AFMoE) over the already-normed input.

        Routing reproduces the inference kernels. "std" (``ext.routing_std``):
        logits from the frozen router gate, top-k over the logits, softmax
        over the selected k in fp32 -- mathematically identical to HF's
        softmax-over-all + renormalize-top-k with ``norm_topk_prob=True``
        (which the Qwen MoE configs assert), since restricting a softmax to a
        subset and renormalizing equals the softmax over that subset's
        logits. "dots" (``ext.routing_ds3_nogroup`` -- AFMoE): sigmoid
        scores, the frozen ``e_score_correction_bias`` added for top-k
        SELECTION only, the selected experts weighted by their unbiased
        scores normalized over the selected set and scaled by
        ``routed_scaling_factor``. The
        routing weights stay differentiable w.r.t. the hidden state (gradients
        flow through the weighted sum into the softmax and router matmul; the
        arg-top-k selection itself is piecewise-constant, exactly as in HF /
        PEFT training). The router itself is frozen (r=0) -- no mainstream
        MoE-LoRA recipe trains it, and no auxiliary load-balancing loss is
        added (HF leaves it off by default for fine-tuning; with a frozen
        router it could not rebalance routing anyway).

        Experts run as a gather -> gated-MLP -> weighted index_add scatter per
        expert with assigned tokens (the HF Qwen3MoeSparseMoeBlock shape),
        each projection through its DiffLinear wrapper so LoRA / pissa /
        quant-aware compose. Accumulation is fp32, matching the inference
        path's float output buffer. The optional shared expert (Qwen3.5-MoE)
        adds ``sigmoid(shared_gate(x)) * shared_mlp(x)``, exactly the
        inference ``add_sigmoid_gate`` kernel. Per-token math throughout, so
        sample packing needs no special case (Qwen3.5-MoE still rejects
        packing at the net level, for its GDN layers).

        Gemma4 layout (``meta["alt_residual_channel"]``, mirroring
        ``BlockSparseMLP.forward``'s ``params["residual"]`` read): routing and
        the routed experts consume the RAW post-attention ``residual`` stream
        through their own pre-norms (``router_pre`` -- an RMSNorm additionally
        scaled by ``hidden**-0.5`` via its ``constant_scale`` -- and
        ``routed_pre``), while the shared expert consumes ``normed2`` (the
        block's ``pre_feedforward_layernorm`` output) as usual. The routed sum
        then passes ``routed_post`` and the shared output ``shared_post``
        before the two are added; the block's outer ``mlp_post_norm`` sandwich
        and ``layer_scalar`` apply on top in ``_block_forward``. All four
        norms are optional per the module (``None`` on Qwen-family MoE, which
        reduces this to the plain path)."""
        bsz, t, d = normed2.shape
        y = normed2.reshape(-1, d)
        nt = y.shape[0]
        num_experts = meta["num_experts"]
        top_k = meta["num_experts_per_tok"]
        # Routing weights + output accumulation promote to >= fp32 (like the
        # fused-CE head): fp32 for half/bf16/fp32 compute, fp64 preserved for
        # the fp64 gradcheck path.
        acc = torch.float64 if y.dtype == torch.float64 else torch.float32

        # Routing / routed-expert input channel: the raw residual (Gemma4) or
        # the normed block input (everything else). getattr defaults keep
        # pre-Gemma4 entries (and the CPU test namespaces) working unchanged.
        if meta.get("alt_residual_channel"):
            assert residual is not None, \
                "alt_residual_channel MoE needs the block's residual stream"
            yr = residual.reshape(-1, d)
        else:
            yr = y
        router_pre = getattr(entry, "router_pre_spec", None)
        routed_pre = getattr(entry, "routed_pre_spec", None)
        z = self._norm(yr, router_pre) if router_pre is not None else yr
        ye = self._norm(yr, routed_pre) if routed_pre is not None else yr
        # Latent MoE (NemoChonk): the routed experts see the latent projection
        # of their input and their weighted sum stays at the latent width
        # until latent_out below. Routing reads the unprojected input.
        latent_in = getattr(entry, "latent_in", None)
        if latent_in is not None:
            ye = latent_in(ye)
        de_w = ye.shape[-1]                                     # routed-sum width

        logits = entry.router(z).to(acc)                        # [nt, E]
        rtype = meta.get("router_type", "std")
        if rtype in ("sqrtsp", "sqrtsp_hash"):
            # DeepSeek-V4 router (inference routing_sqrtsp / routing_sqrtsp_hash):
            # affinity sqrt(softplus(logits)); selection by top-k over
            # affinity + e_score_correction_bias ("sqrtsp"), or from the frozen
            # tid2eid table indexed by the token ids (hash-MoE bootstrap
            # layers, "sqrtsp_hash"); the selected experts weighted by their
            # raw affinities normalized over the selected set (+1e-20) and
            # scaled by routed_scaling_factor. Differentiable through the
            # affinities; the selection is piecewise-constant / fixed.
            # Asymptotically exact tail branch avoids 0 * inf = NaN in sqrt
            # backward when F.softplus(z) underflows to 0 on very negative
            # unselected router logits (M08): for z < -40, sqrt(log(1+e^z)) ==
            # exp(0.5 * z) to full float64 precision with finite derivative.
            scores = torch.where(
                logits < -40.0,
                torch.exp(0.5 * logits.clamp_max(-40.0)),
                torch.sqrt(F.softplus(logits.clamp_min(-40.0))),
            )                                                   # [nt, E] >=fp32
            if rtype == "sqrtsp_hash":
                assert input_ids is not None, \
                    "sqrtsp_hash (DeepSeek-V4 hash-MoE) routing needs the input ids"
                table = meta["tid2eid"]
                ids = input_ids.reshape(-1).to(table.device)
                assert ids.shape[0] == nt, \
                    f"hash routing: {nt} hidden rows but {ids.shape[0]} input ids"
                top_idx = table[ids].to(device=y.device, dtype=torch.long)   # [nt, k]
            else:
                e_bias = meta.get("e_score_bias")
                sel_scores = scores if e_bias is None \
                    else scores + e_bias.to(acc).to(scores.device)
                _, top_idx = torch.topk(sel_scores, top_k, dim=-1)
            weights = scores.gather(1, top_idx)                 # [nt, k]
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            weights = weights * meta.get("routed_scaling_factor", 1.0)
        elif rtype in ("dots", "ds3"):
            # Ungrouped sigmoid router (AFMoE / dots.llm1; NemoChonk's "ds3"
            # with a single group is the same selection and weights -- the
            # grouped form is rejected at construction), mirroring the
            # inference routing_dots / ext.routing_ds3_nogroup: sigmoid
            # scores; e_score_correction_bias added for the top-k SELECTION
            # only; the selected experts weighted by their UNBIASED scores,
            # normalized over the selected set (+1e-20, the kernel's guard),
            # scaled by routed_scaling_factor. Differentiable w.r.t. the
            # hidden state through sigmoid/gather/normalize; the arg-top-k
            # selection (and the bias, which only shifts it) is
            # piecewise-constant, exactly as in the HF reference.
            scores = torch.sigmoid(logits)                      # [nt, E] >=fp32
            e_bias = meta.get("e_score_bias")
            sel_scores = scores if e_bias is None \
                else scores + e_bias.to(acc).to(scores.device)
            _, top_idx = torch.topk(sel_scores, top_k, dim=-1)
            weights = scores.gather(1, top_idx)                 # [nt, k]
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            weights = weights * meta.get("routed_scaling_factor", 1.0)
        else:
            top_logits, top_idx = torch.topk(logits, top_k, dim=-1)
            weights = torch.softmax(top_logits, dim=-1)         # [nt, k] >=fp32
            pes = meta.get("per_expert_scale")
            if pes is not None:
                weights = weights * pes.to(acc).to(weights.device)[top_idx]

        act = F.silu if meta["activation"] == "silu" \
            else (lambda z: F.gelu(z, approximate="tanh"))
        expert_gated = meta.get("gated", True)
        if not expert_gated:
            # Ungated routed experts (NemoChonk): down(act(up(x))).
            def gated(g, u):
                return self._ungated_act(meta["activation"], u, meta.get("act_limit", 0.0))
        elif meta["activation"] == "swiglu_softcap":
            # Inkling2 routed experts: softcap(g) * sigmoid(g) * softcap(u).
            lim_g, lim_u = meta["act_limit"], meta["act_limit2"]

            def gated(g, u):
                return ink.softcap_swiglu(g, u, lim_g, lim_u)
        else:
            def gated(g, u):
                return self._gated_act(act, g, u, meta.get("act_limit", 0.0))

        # Group token assignments by expert: one sort, then per-expert
        # contiguous slices (the inference forward's batched layout). The
        # bincount round-trip to host is one small sync per MoE layer --
        # unavoidable for data-dependent expert batching (inference pays the
        # same). stable sort so the grad-checkpoint recompute reproduces the
        # exact fp reduction order.
        flat_idx = top_idx.reshape(-1)                          # [nt*k]
        flat_w = weights.reshape(-1)                            # [nt*k] fp32
        flat_tok = torch.arange(nt, device=y.device).repeat_interleave(top_k)
        order = torch.argsort(flat_idx, stable=True)
        tok_sorted = flat_tok[order]
        w_sorted = flat_w[order]
        counts = torch.bincount(flat_idx, minlength=num_experts).tolist()

        banks = self._expert_banks(entry)
        if banks is not None and all(b.active() for b in banks if b is not None):
            # Stacked path (training.expert_bank): each projection of every
            # routed expert in one reconstruct + grouped GEMM over the sorted
            # rows. A token's k expert outputs are then summed in slot order,
            # a fixed order the checkpoint recompute reproduces.
            hit = [e for e in range(num_experts) if counts[e]]
            row_e = flat_idx[order]
            xs = ye.index_select(0, tok_sorted)                 # [nt*k, d]
            bg, bu, bd = banks
            h = gated(bg.forward(xs, row_e, hit, counts) if bg is not None else None,
                      bu.forward(xs, row_e, hit, counts))
            de = bd.forward(h, row_e, hit, counts).to(acc) * w_sorted.unsqueeze(1)
            slots = torch.empty_like(de).index_copy(0, order, de)
            out = slots.view(nt, top_k, de_w).sum(dim=1)
        else:
            out = torch.zeros(nt, de_w, dtype=acc, device=y.device)
            # Long-sequence MoE VRAM guard: at T=100k-233k with top-10 x 4096
            # hidden dim, keeping all 512 experts' intermediates (u/tanh/relu/h)
            # live simultaneously for autograd costs 65-150 GiB of VRAM.
            # Checkpointing groups of experts bounds peak _moe_out VRAM to ~3 GiB
            # with zero change to reduction order (bit-identical).
            _moe_ckpt_nt = int(os.environ.get("EXL3_MOE_CKPT_TOKENS", "16384"))
            _moe_grp = int(os.environ.get("EXL3_MOE_CKPT_GROUP", "16"))
            _exp_chunk = int(os.environ.get("EXL3_EXPERT_CHUNK_TOKENS", "16384"))
            if torch.is_grad_enabled() and _moe_ckpt_nt > 0 and nt > _moe_ckpt_nt:
                _offsets = [0]
                for _c in counts:
                    _offsets.append(_offsets[-1] + _c)
                for _g0 in range(0, num_experts, _moe_grp):
                    _g1 = min(num_experts, _g0 + _moe_grp)
                    _s0, _s1 = _offsets[_g0], _offsets[_g1]
                    if _s0 == _s1:
                        continue
                    def _run_grp(_ye, _gw, _g0=_g0, _g1=_g1, _s0=_s0):
                        _parts = []
                        for _e in range(_g0, _g1):
                            _es, _ee = _offsets[_e], _offsets[_e + 1]
                            if _es == _ee:
                                continue
                            _toks = tok_sorted[_es:_ee]
                            _w = _gw[_es - _s0:_ee - _s0].unsqueeze(1)
                            if _exp_chunk > 0 and (_ee - _es) > _exp_chunk:
                                _g_in = torch.is_grad_enabled()
                                for _ts, _ws in zip(
                                    torch.split(_toks, _exp_chunk, dim=0),
                                    torch.split(_w, _exp_chunk, dim=0),
                                ):
                                    def _run_sub(_ye_s, _ws_s, _e=_e, _ts=_ts):
                                        _xe = _ye_s.index_select(0, _ts)
                                        _h = gated(entry.expert_gates[_e](_xe) if expert_gated else None,
                                                   entry.expert_ups[_e](_xe))
                                        _de = entry.expert_downs[_e](_h)
                                        return _de.to(acc) * _ws_s
                                    if _g_in:
                                        _parts.append(torch.utils.checkpoint.checkpoint(
                                            _run_sub, _ye, _ws, use_reentrant=False))
                                    else:
                                        _parts.append(_run_sub(_ye, _ws))
                            else:
                                _xe = _ye.index_select(0, _toks)
                                _h = gated(entry.expert_gates[_e](_xe) if expert_gated else None,
                                           entry.expert_ups[_e](_xe))
                                _de = entry.expert_downs[_e](_h)
                                _parts.append(_de.to(acc) * _w)
                        return torch.cat(_parts, dim=0)
                    _g_de = torch.utils.checkpoint.checkpoint(
                        _run_grp, ye, w_sorted[_s0:_s1], use_reentrant=False)
                    out.index_add_(0, tok_sorted[_s0:_s1], _g_de)
            else:
                start = 0
                for e in range(num_experts):
                    end = start + counts[e]
                    if end == start:
                        continue                                    # no tokens routed here
                    if _exp_chunk > 0 and (end - start) > _exp_chunk:
                        for c0 in range(start, end, _exp_chunk):
                            c1 = min(c0 + _exp_chunk, end)
                            toks = tok_sorted[c0:c1]
                            w = w_sorted[c0:c1].unsqueeze(1)
                            xe = ye.index_select(0, toks)
                            h = gated(entry.expert_gates[e](xe) if expert_gated else None,
                                      entry.expert_ups[e](xe))
                            de = entry.expert_downs[e](h)
                            out.index_add_(0, toks, de.to(acc) * w)
                    else:
                        toks = tok_sorted[start:end]
                        w = w_sorted[start:end].unsqueeze(1)            # [c, 1] >=fp32
                        xe = ye.index_select(0, toks)                   # [c, d]
                        h = gated(entry.expert_gates[e](xe) if expert_gated else None,
                                  entry.expert_ups[e](xe))
                        de = entry.expert_downs[e](h)                   # [c, d] compute dtype
                        out.index_add_(0, toks, de.to(acc) * w)
                    start = end

        # Gemma4: the routed output sum is normed before the shared expert is
        # added (post_feedforward_layernorm_2 in the checkpoint).
        routed_post = getattr(entry, "routed_post_spec", None)
        if routed_post is not None:
            out = self._norm(out, routed_post)

        # Latent MoE: RMSNorm on the routed latent sum (inference emits it
        # half), then latent_out back to the residual width.
        if latent_in is not None:
            lat_norm = getattr(entry, "latent_norm_spec", None)
            if lat_norm is not None:
                out = self._norm(out, lat_norm)
            out = entry.latent_out(out.to(normed2.dtype)).to(acc)

        # Shared expert (always active), gated by sigmoid(shared_gate(x)).
        # Gemma4 has no shared gate but norms the shared output
        # (post_feedforward_layernorm_1) before adding it to the routed sum.
        if len(entry.ups) and not meta.get("shared_gated", True):
            # Ungated shared expert (NemoChonk shared_w1 / shared_w2).
            sh = self._ungated_mlp(entry.ups, entry.downs,
                                   meta.get("shared_activation") or meta["activation"], y,
                                   act_limit=meta.get("shared_act_limit", 0.0))
            out = out + sh.to(acc)
        elif len(entry.gates):
            sh = self._gated_mlp(entry.gates, entry.ups, entry.downs,
                                 meta.get("shared_activation") or meta["activation"], y,
                                 act_limit=meta.get("shared_act_limit", 0.0))
            shared_post = getattr(entry, "shared_post_spec", None)
            if shared_post is not None:
                sh = self._norm(sh, shared_post)
            if entry.shared_gate is not None:
                g = torch.sigmoid(entry.shared_gate(y).to(acc))  # [nt, 1]
                out = out + g * sh.to(acc)
            else:
                out = out + sh.to(acc)

        return out.view(bsz, t, d).to(normed2.dtype)

    # --- GatedDeltaNet (linear attention) block forward --------------------

    def _gdn_delta_rule(self, q, k, v, g, beta):
        """Dispatch the gated delta rule: fla's chunked Triton kernel (the same
        one exllamav3's inference prefill uses -- autograd-capable, O(t) memory)
        on CUDA fp16/bf16, else the sequential fp32 reference (CPU / fp32
        validate / gradcheck). q/k arrive RAW; both paths L2-normalize per head
        internally. Shapes: q/k [b,t,nk,dk], v [b,t,nv,dv], g/beta [b,t,nv];
        returns [b,t,nv,dv]."""
        if g.dim() == 4:
            # KDA (per-k-channel decay, g [b,t,nv,dk]): fla's chunked KDA
            # kernel (autograd-capable; the same math exllamav3's inference
            # prefill runs through its vendored forward-only copy), else the
            # sequential fp32 reference.
            kda_fn = _fla_kda_fn()
            use_kda = (kda_fn is not None and q.is_cuda and self.attn_impl != "eager"
                       and self.compute_dtype in (torch.float16, torch.bfloat16))
            if use_kda:
                cd = self.compute_dtype
                core, _ = kda_fn(
                    q.to(cd), k.to(cd), v.to(cd),
                    g=g.float(), beta=beta.to(cd),
                    initial_state=None, output_final_state=False,
                    use_qk_l2norm_in_kernel=True,
                )
                return core
            return kda_delta_rule_reference(q, k, v, g, beta)
        fla_fn = _fla_chunk_fn()
        use_fla = (fla_fn is not None and q.is_cuda and self.attn_impl != "eager"
                   and self.compute_dtype in (torch.float16, torch.bfloat16))
        if use_fla:
            cd = self.compute_dtype
            q_c, k_c, v_c, g_f, b_c = (
                q.to(cd), k.to(cd), v.to(cd), g.float(), beta.to(cd)
            )
            seg_len = int(os.environ.get("EXL3_GDN_SEG_LEN", "65536"))
            t_tot = q_c.shape[1]
            if seg_len > 0 and t_tot > seg_len:
                # Exact segmented recurrence: passes only the [B, H, K, V]
                # recurrent state (~384 KB) across segments, cutting peak FLA
                # VRAM by 2x-3.5x on 100k-233k+ sequences with 0.00e+00 diff.
                state = None
                outs = []
                use_ckpt = torch.is_grad_enabled()
                for qs, ks, vs, gs, bs in zip(
                    torch.split(q_c, seg_len, dim=1),
                    torch.split(k_c, seg_len, dim=1),
                    torch.split(v_c, seg_len, dim=1),
                    torch.split(g_f, seg_len, dim=1),
                    torch.split(b_c, seg_len, dim=1),
                ):
                    if use_ckpt:
                        if state is None:
                            def _seg0(_q, _k, _v, _g, _b):
                                return fla_fn(
                                    _q.contiguous(), _k.contiguous(), _v.contiguous(),
                                    g=_g.contiguous(), beta=_b.contiguous(),
                                    initial_state=None, output_final_state=True,
                                    use_qk_l2norm_in_kernel=True,
                                )
                            out_s, state = torch.utils.checkpoint.checkpoint(
                                _seg0, qs, ks, vs, gs, bs, use_reentrant=False,
                            )
                        else:
                            def _segN(_q, _k, _v, _g, _b, _st):
                                return fla_fn(
                                    _q.contiguous(), _k.contiguous(), _v.contiguous(),
                                    g=_g.contiguous(), beta=_b.contiguous(),
                                    initial_state=_st, output_final_state=True,
                                    use_qk_l2norm_in_kernel=True,
                                )
                            out_s, state = torch.utils.checkpoint.checkpoint(
                                _segN, qs, ks, vs, gs, bs, state, use_reentrant=False,
                            )
                    else:
                        out_s, state = fla_fn(
                            qs.contiguous(), ks.contiguous(), vs.contiguous(),
                            g=gs.contiguous(), beta=bs.contiguous(),
                            initial_state=state, output_final_state=True,
                            use_qk_l2norm_in_kernel=True,
                        )
                    outs.append(out_s)
                return torch.cat(outs, dim=1)
            core, _ = fla_fn(
                q_c, k_c, v_c,
                g=g_f, beta=b_c,
                initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
            return core
        return gdn_delta_rule_reference(q, k, v, g, beta)

    def _gdn_forward(self, meta, entry, hidden):
        """One GatedDeltaNet decoder block (Qwen3.5/3.6 linear-attention layer):
        pre-norm -> split q/k/v + z + b/a projections -> causal depthwise conv +
        SiLU -> gated delta rule -> gated RMSNorm * silu(z) -> o_proj residual,
        then the standard gated-MLP half. Stateless (sequences start at position
        0), so the inference path's zero conv/recurrent state is reproduced
        exactly; no RoPE, no attention mask (the recurrence is causal by
        construction). Right-padding is safe: pad positions produce garbage that
        never feeds back into real positions and is masked from the loss."""
        bsz, t = hidden.shape[:2]
        nk, nv = meta["num_k_heads"], meta["num_v_heads"]
        dk, dv = meta["k_head_dim"], meta["v_head_dim"]
        k_dim, v_dim = nk * dk, nv * dv

        normed, post = self._site_in(hidden, entry, "attn")
        if meta.get("gdp"):
            # Gated DeltaProduct (NemoChonk): separate q/k/v projections
            # packed [q | k (P per head) | v (P per head)] for the conv, then
            # P delta-rule steps per token (training.gdn, Gated DeltaProduct).
            P = meta["num_householder"]
            _gdp_chunk = int(os.environ.get("EXL3_GDP_CHUNK_TOKENS", "16384"))
            _fla_fn = _fla_chunk_fn()
            _use_gdp_chunk = (
                _gdp_chunk > 0 and t > _gdp_chunk
                and _fla_fn is not None and normed.is_cuda
                and self.attn_impl != "eager"
                and self.compute_dtype in (torch.float16, torch.bfloat16)
            )
            if _use_gdp_chunk:
                # Exact recurrent chunking across the entire GDP sublayer:
                # passes only the (K-1)-token causal conv tail (~100 KB) and
                # [b, nv, dk, dv] FLA state (~384 KB) across chunks so full-seq
                # qkv/x/q/k/v/core (30-120 GiB on 178k-233k traces) are never
                # materialized, capping peak GDP VRAM at ~12-14 GiB.
                cd = self.compute_dtype
                cw = meta["conv1d_weight"]
                cb = meta["conv1d_bias"]
                conv_dim = cw.shape[0]
                conv_pad = cw.shape[-1] - 1
                a_log, dt_bias = meta["a_log"], meta["dt_bias"]
                beta_scale, glb = meta["beta_scale"], meta.get("gate_lower_bound")
                use_ckpt = torch.is_grad_enabled()
                conv_tail = normed.new_zeros(bsz, conv_pad, conv_dim, dtype=cd)
                rec_state = None
                outs = []

                def _gdp_step(_n, _ct, _st):
                    _b, _tc, _ = _n.shape
                    _qkv = torch.cat((entry.q_proj(_n), entry.k_proj(_n),
                                      entry.v_proj(_n)), dim=-1)
                    _z = entry.z_proj(_n).view(_b, _tc, nv, dv)
                    _beta, _g = gdp_beta_g(
                        entry.b_proj(_n), entry.a_proj(_n),
                        a_log, dt_bias, P, beta_scale, glb,
                    )
                    if conv_pad > 0:
                        _qkv_cat = torch.cat((_ct.to(_qkv.dtype), _qkv), dim=1)
                        _new_ct = _qkv_cat[:, -conv_pad:, :].contiguous()
                    else:
                        _qkv_cat = _qkv
                        _new_ct = _ct
                    _y = F.conv1d(
                        _qkv_cat.transpose(1, 2),
                        cw.unsqueeze(1).to(_qkv.dtype),
                        cb.to(_qkv.dtype) if cb is not None else None,
                        padding=0, groups=conv_dim,
                    )
                    _x = F.silu(_y).transpose(1, 2)
                    del _qkv, _qkv_cat, _y
                    _q, _k, _v = gdp_expand_qkv(_x, nk, nv, dk, dv, P)
                    del _x
                    _core, _nst = _fla_fn(
                        _q.to(cd), _k.to(cd), _v.to(cd),
                        g=_g.float(), beta=_beta.to(cd),
                        initial_state=_st, output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                    )
                    del _q, _k, _v, _g, _beta
                    _core = _core[:, P - 1::P].contiguous()
                    _core = gdn_gated_rmsnorm(_core, entry.gdn_norm_spec, _z)
                    del _z
                    _ao = entry.o_proj(_core.reshape(_b, _tc, v_dim))
                    return _ao, _new_ct, _nst

                for _ch in torch.split(normed, _gdp_chunk, dim=1):
                    if use_ckpt:
                        if rec_state is None:
                            def _gdp_step0(_n, _ct):
                                return _gdp_step(_n, _ct, None)
                            _ao, conv_tail, rec_state = torch.utils.checkpoint.checkpoint(
                                _gdp_step0, _ch, conv_tail, use_reentrant=False,
                            )
                        else:
                            _ao, conv_tail, rec_state = torch.utils.checkpoint.checkpoint(
                                _gdp_step, _ch, conv_tail, rec_state, use_reentrant=False,
                            )
                    else:
                        _ao, conv_tail, rec_state = _gdp_step(_ch, conv_tail, rec_state)
                    outs.append(_ao)
                attn_out = torch.cat(outs, dim=1)
                del outs, conv_tail, rec_state
            else:
                qkv = torch.cat((entry.q_proj(normed), entry.k_proj(normed),
                                 entry.v_proj(normed)), dim=-1)
                z = entry.z_proj(normed).view(bsz, t, nv, dv)      # output gate
                beta, g = gdp_beta_g(
                    entry.b_proj(normed), entry.a_proj(normed),
                    meta["a_log"], meta["dt_bias"], P, meta["beta_scale"],
                    meta.get("gate_lower_bound"),
                )                                                  # [b, t*P, nv] fp32 each
                x = gdn_causal_conv1d_silu(qkv.transpose(1, 2), meta["conv1d_weight"],
                                           meta["conv1d_bias"]).transpose(1, 2)
                del qkv
                q, k, v = gdp_expand_qkv(x, nk, nv, dk, dv, P)
                del x
                core = self._gdn_delta_rule(q, k, v, g, beta)      # [b, t*P, nv, dv]
                del q, k, v, g, beta
                core = core[:, P - 1::P].contiguous()              # drop the full [b, t*P] view
                core = gdn_gated_rmsnorm(core, entry.gdn_norm_spec, z)
                del z
                attn_out = entry.o_proj(core.reshape(bsz, t, v_dim))
                del core
            alt = self._alt_mlp_input(hidden, entry)           # pre-attention streams
            hidden = self._site_out(hidden, attn_out, entry, "attn", post)
            del attn_out, normed, post
            return self._mlp_half(meta, entry, hidden, alt)
        qkv = entry.qkv_proj(normed)                       # [b, t, 2*k_dim + v_dim]
        if meta.get("kda"):
            # KDA: low-rank output gate (no activation between the halves;
            # the gated norm applies sigmoid), beta from b_proj, per-channel
            # decay from the low-rank forget gate (training.gdn.kda_beta_g).
            z = entry.g_b_proj(entry.g_a_proj(normed)).view(bsz, t, nv, dv)
            beta, g = kda_beta_g(
                entry.b_proj(normed), entry.f_b_proj(entry.f_a_proj(normed)),
                meta["a_log"], meta["dt_bias"], meta.get("gate_lower_bound"),
                meta["beta_scale"],
            )                                              # [b,t,nv], [b,t,nv,dk] fp32
        else:
            z = entry.z_proj(normed).view(bsz, t, nv, dv)      # output gate
            beta, g = gdn_beta_g(
                entry.b_proj(normed), entry.a_proj(normed),
                meta["a_log"], meta["dt_bias"], meta["beta_scale"],
            )                                                  # [b, t, nv] fp32 each

        # Causal depthwise conv + SiLU over the packed q|k|v channels, in the
        # activation dtype (fp32 on the validate path, compute dtype in training;
        # the inference kernel runs bf16).
        x = qkv.transpose(1, 2)                            # [b, dim, t]
        x = gdn_causal_conv1d_silu(x, meta["conv1d_weight"], meta["conv1d_bias"])
        x = x.transpose(1, 2)                              # [b, t, dim]

        q, k, v = torch.split(x, [k_dim, k_dim, v_dim], dim=-1)
        q = q.view(bsz, t, nk, dk)
        k = k.view(bsz, t, nk, dk)
        v = v.view(bsz, t, nv, dv)

        core = self._gdn_delta_rule(q, k, v, g, beta)      # [b, t, nv, dv]
        core = gdn_gated_rmsnorm(core, entry.gdn_norm_spec, z)
        attn_out = entry.o_proj(core.reshape(bsz, t, v_dim))
        hidden = self._site_out(hidden, attn_out, entry, "attn", post)

        normed2, post2 = self._site_in(hidden, entry, "mlp")
        mlp_out = self._mlp_out(meta, entry, normed2,
                                residual=hidden if hidden.dim() == 3 else None)
        hidden = self._site_out(hidden, mlp_out, entry, "mlp", post2)

        ls = meta.get("layer_scalar")
        if ls is not None:
            hidden = (hidden * ls).to(hidden.dtype)
        return hidden

    # --- DeepSeek-V4 attention block forward -------------------------------

    @staticmethod
    def _rope_gptj_trailing(x, inv_freq, positions, rope_dim, sign=1.0):
        """GPT-J (interleaved-pair) rotation of the TRAILING ``rope_dim`` dims
        of ``x`` ``[b, t, h, D]`` at per-token ``positions`` ``[b, t]`` (the
        inference ``ext.rope`` with ``RopeStyle.GPTJ`` and ``rotate_offset =
        D - rope_dim``; ``sign = -1`` is the eq. 26 de-rotation). fp32 math,
        returned in ``x``'s dtype."""
        D = x.shape[-1]
        if rope_dim <= 0:
            return x
        head, tail = x[..., :D - rope_dim], x[..., D - rope_dim:].float()
        freqs = positions.float().unsqueeze(-1) * inv_freq.float().view(1, 1, -1)   # [b,t,rd/2]
        cos = freqs.cos().repeat_interleave(2, dim=-1).unsqueeze(2)                # [b,t,1,rd]
        sin = (sign * freqs.sin()).repeat_interleave(2, dim=-1).unsqueeze(2)
        x1, x2 = tail[..., 0::2], tail[..., 1::2]
        rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
        out = (tail * cos + rot * sin).to(x.dtype)
        return torch.cat((head, out), dim=-1)

    def _dsv4_compress(self, meta, entry, normed, bsz, t):
        """The stateless compressor (``DSV4Compressor.forward`` with no state;
        ``_forward_nc``): complete windows of ``m`` tokens only (remainder
        dropped), per-channel softmax over the window of ``gate + ape``
        weighting the window's kv rows, the compressor norm, then the rope
        slice rotated at the window's first-token position ``w * m`` with the
        compress table. CSA (overlapping): each entry pools the previous
        window's Ca half (zero rows, -inf gates at w = 0) and this window's Cb
        half. Returns ``[b, nw, hd]`` or None (no complete window)."""
        comp = meta["compressor"]
        m, hd = meta["compress_rate"], comp["head_dim"]
        nw = t // m
        if nw == 0:
            return None
        kv = entry.comp_wkv(normed).float()[:, :nw * m]            # [b, nw*m, W]
        gate = entry.comp_wgate(normed).float()[:, :nw * m]
        kv = kv.view(bsz, nw, m, -1)
        gate = gate.view(bsz, nw, m, -1) + comp["ape"].to(gate.dtype).to(gate.device)
        if comp["overlapping"]:
            ca_kv, cb_kv = kv[..., :hd], kv[..., hd:]
            ca_g, cb_g = gate[..., :hd], gate[..., hd:]
            prev_kv = torch.cat((ca_kv.new_zeros(bsz, 1, m, hd), ca_kv[:, :-1]), dim=1)
            prev_g = torch.cat((ca_g.new_full((bsz, 1, m, hd), -float("inf")), ca_g[:, :-1]), dim=1)
            kv = torch.cat((prev_kv, cb_kv), dim=2)                # [b, nw, 2m, hd]
            gate = torch.cat((prev_g, cb_g), dim=2)
        pooled = (kv * torch.softmax(gate, dim=2)).sum(dim=2)      # [b, nw, hd] fp32
        pooled = self._norm(pooled.to(self.compute_dtype), comp["norm"])
        wpos = (torch.arange(nw, device=pooled.device) * m).unsqueeze(0).expand(bsz, nw)
        pooled = self._rope_gptj_trailing(pooled.unsqueeze(2), meta["inv_freq_compress"],
                                          wpos, comp["rope_dim"]).squeeze(2)
        return pooled

    def _dsv4_forward(self, meta, entry, hidden, position_ids, attention_mask, input_ids):
        """One DeepSeek-V4 decoder block (``DSV4Attention._forward_nc`` +
        the hc / MoE half). Attention per head over ``[this chunk's kv rows
        (sliding) ++ compressed entries]`` with V == K (one shared kv row),
        an extra sink logit per head in the softmax denominator, the output's
        rope slice de-rotated at the query position, then the grouped
        low-rank output projection. Masks: sliding key j visible to query i
        iff j <= i and i - j < window (and j not a pad key); compressed entry
        w visible iff w < (i + 1) // m. Eager fp32 scores (no flash kernel
        for this form). Right-padding only; no packing (rejected up front)."""
        normed, post = self._site_in(hidden, entry, "attn")
        attn_out = self._dsv4_attention(meta, entry, normed, position_ids, attention_mask)
        hidden = self._site_out(hidden, attn_out, entry, "attn", post)

        normed2, post2 = self._site_in(hidden, entry, "mlp")
        mlp_out = self._mlp_out(meta, entry, normed2,
                                residual=hidden if hidden.dim() == 3 else None,
                                input_ids=input_ids)
        hidden = self._site_out(hidden, mlp_out, entry, "mlp", post2)
        ls = meta.get("layer_scalar")
        if ls is not None:
            hidden = (hidden * ls).to(hidden.dtype)
        return hidden

    def _dsv4_attention(self, meta, entry, normed, position_ids, attention_mask=None):
        """The attention sublayer of a DSV4 block on its normed input
        ``[b, t, d]`` -> ``[b, t, d]`` (see ``_dsv4_forward``)."""
        bsz, t = normed.shape[:2]
        H, D, rd = meta["num_q_heads"], meta["head_dim"], meta["rope_head_dim"]
        G = meta["o_groups"]
        m, lt = meta["compress_rate"], meta["layer_type"]
        cd = self.compute_dtype
        dev = normed.device
        pos = position_ids if position_ids.dim() == 2 else position_ids[0]

        # Queries: q_a -> q_norm -> q_b -> unweighted per-head norm -> rope slice
        q = entry.q_b_proj(self._norm(entry.q_a_proj(normed), entry.q_a_norm_spec))
        q = q.view(bsz, t, H, D)
        q = self._norm(q, {"weight": None, "eps": entry.kv_norm_spec["eps"],
                           "bias": 0.0, "scale": 1.0})
        q = self._rope_gptj_trailing(q, meta["inv_freq"], pos, rd)
        # The shared kv row: wkv -> kv_norm -> rope slice
        kv = self._norm(entry.wkv(normed), entry.kv_norm_spec).view(bsz, t, 1, D)
        kv = self._rope_gptj_trailing(kv, meta["inv_freq"], pos, rd).squeeze(2)   # [b, t, D]

        comp = self._dsv4_compress(meta, entry, normed, bsz, t) if lt in ("csa", "hca") else None
        nw = 0 if comp is None else comp.shape[1]
        keys = kv if comp is None else torch.cat((kv, comp.to(kv.dtype)), dim=1)   # [b, t+nw, D]

        # Additive mask [b, 1, t, t + nw]: sliding window on the raw keys,
        # the causal complete-window bound on the compressed entries.
        i = torch.arange(t, device=dev).unsqueeze(1)
        j = torch.arange(t, device=dev).unsqueeze(0)
        win = (j <= i) & ((i - j) < meta["sliding_window"])        # [t, t]
        win = win.unsqueeze(0).expand(bsz, t, t)
        if attention_mask is not None:
            win = win & attention_mask.to(dev).bool().unsqueeze(1)   # pad keys hidden
        if nw:
            w = torch.arange(nw, device=dev).view(1, 1, nw)
            vis = w < ((pos.to(dev) + 1) // m).unsqueeze(-1)          # [b, t, nw]
            allow = torch.cat((win, vis), dim=-1)
        else:
            allow = win
        mask = torch.zeros(allow.shape, dtype=torch.float32, device=dev)
        mask = mask.masked_fill(~allow, float("-inf")).unsqueeze(1)   # [b, 1, t, t+nw]

        qf = q.transpose(1, 2).float()                               # [b, H, t, D]
        kf = keys.float().unsqueeze(1)                               # [b, 1, t+nw, D]
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * meta["sm_scale"] + mask
        sink = meta["sinks"].to(device=dev, dtype=scores.dtype).view(1, H, 1, 1).expand(bsz, H, t, 1)
        probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
        o = torch.matmul(probs, kf)                                  # [b, H, t, D]
        o = o.transpose(1, 2)                                        # [b, t, H, D]
        o = self._rope_gptj_trailing(o, meta["inv_freq"], pos, rd, sign=-1.0).to(cd)
        # Grouped low-rank output projection: heads [g*hpg, (g+1)*hpg) -> wo_a[g] -> cat -> wo_b
        hpg = H // G
        og = o.reshape(bsz, t, G, hpg * D)
        o_lat = torch.cat([entry.wo_a[g](og[:, :, g]) for g in range(G)], dim=-1)
        return entry.wo_b(o_lat)

    # --- ShortConv (LFM2 gated causal conv) block forward ------------------

    def _inkling_forward(self, meta, entry, hidden, position_ids, attention_mask=None, inst=0):
        """One Inkling2 block over the fp32 block-state stack ``[b, t, slots,
        d]`` (training.inkling; mirrors TransformerBlock.forward with
        AttnResidual sites and Attention.decode_flash_attn_nc):

        attention site in (mix of the block states per role, loop messages on
        a later pass, role norms) -> q/k/v/gate projections from their own
        inputs -> causal convs on k and v -> unweighted RMS on v -> clip on q
        (learned scale, log position scale) and k -> scores + relative bias on
        the nearest keys + per-query sink logit -> sigmoid output gate ->
        o_proj -> attention site out (output conv, add / push block) -> MLP
        site in -> routed experts -> MLP site out.

        Scores, the stack and every site run in fp32; the Linears run in the
        compute dtype, as the inference block hands them half inputs."""
        spec = entry.ink
        cd = self.compute_dtype
        bsz, t = hidden.shape[:2]
        nq, nkv, hd = meta["num_q_heads"], meta["num_kv_heads"], meta["head_dim"]
        later = inst > 0

        def norm_fn(x, nspec):
            return self._norm(x, nspec)

        hidden, ins = ink.site_in(hidden, spec["attn_site"], later, norm_fn)
        ins = [x.to(cd) for x in ins]
        xq, xk, xv = ins[0], ins[min(1, len(ins) - 1)], ins[min(2, len(ins) - 1)]

        q = entry.q_proj(xq).view(bsz, t, nq, hd)
        gate = entry.g_proj(xq)                                     # [b, t, nq*hd]
        k = ink.causal_conv(entry.k_proj(xk), spec["k_conv"], xk).to(cd).view(bsz, t, nkv, hd)
        v = ink.causal_conv(entry.v_proj(xv), spec["v_conv"], xv).to(cd).view(bsz, t, nkv, hd)
        if entry.v_norm_spec is not None:
            v = self._norm(v, entry.v_norm_spec)

        pos = position_ids if position_ids.dim() == 2 else None
        rel = entry.rel_proj(xq)[..., : nq * spec["d_rel"]].view(bsz, t, nq, spec["d_rel"])
        rel = ink.head_clip(rel, spec["rel_clip"], pos)
        sinks = entry.sink_proj(xq)[..., :nq]
        q = ink.head_clip(q, spec["q_clip"], pos)
        k = ink.head_clip(k, spec["k_clip"], pos)

        window = meta["sliding_window"]             # query-inclusive, -1 = full
        o = ink.rel_attention(
            q, k, v, meta["sm_scale"],
            window_left=window - 1 if window and window > 0 else -1,
            sinks=sinks, rel_states=rel, rel_bank=spec["rel_bank"],
            key_mask=attention_mask.bool() if attention_mask is not None else None,
        )                                                           # [b, t, nq, hd] fp32
        ctx = o.reshape(bsz, t, nq * hd)
        ctx = ctx * torch.sigmoid(gate.to(ctx.dtype))
        hidden = ink.site_out(hidden, entry.o_proj(ctx), spec["attn_site"])

        hidden, ins = ink.site_in(hidden, spec["mlp_site"], later, norm_fn)
        mlp_out = self._mlp_out(meta, entry, ins[0].to(cd))
        return ink.site_out(hidden, mlp_out, spec["mlp_site"])

    def _shortconv_forward(self, meta, entry, hidden):
        """One ShortConv decoder block (LFM2 / LFM2-MoE ``conv`` layer):
        pre-norm -> in_proj -> ``b | c | x`` split -> causal depthwise conv over
        ``b * x`` -> ``c`` gate -> out_proj residual, then the standard MLP
        half (dense or MoE). Stateless (sequences start at position 0), so the
        inference path's zero conv state is reproduced exactly by a left pad of
        ``kernel - 1`` zeros; no RoPE, no attention mask (the conv is causal
        by construction). Right-padding is safe: pad positions only ever feed
        later pad positions, which are masked from the loss."""
        normed, post = self._site_in(hidden, entry, "attn")
        bcx = entry.in_proj(normed)                        # [b, t, 3*hidden]
        y = shortconv_mix(bcx, meta["conv1d_weight"], meta["conv1d_bias"])
        attn_out = entry.out_proj(y)
        hidden = self._site_out(hidden, attn_out, entry, "attn", post)

        normed2, post2 = self._site_in(hidden, entry, "mlp")
        mlp_out = self._mlp_out(meta, entry, normed2,
                                residual=hidden if hidden.dim() == 3 else None)
        hidden = self._site_out(hidden, mlp_out, entry, "mlp", post2)

        ls = meta.get("layer_scalar")
        if ls is not None:
            hidden = (hidden * ls).to(hidden.dtype)
        return hidden

    # --- attention backend selection -------------------------------------

    def _attn_mode_for(self, meta, mem_eff: bool) -> str:
        """Per-block attention backend: "flash" (FA2, head_dim<=256), "sdpa"
        (head_dim>256 full-causal no-softcap -- torch's mem-efficient backend, O(t),
        per-document under packing for isolation), else "eager". mem_eff gates the
        memory-efficient kernels (CUDA + fp16/bf16)."""
        if not mem_eff:
            return "eager"
        hd = meta["head_dim"]
        if meta.get("v_head_dim", hd) != hd:
            # FA2 / the mem-efficient SDPA backend take one head dim for
            # q/k/v; an MLA layer with v_head_dim != qk_head_dim is eager.
            return "eager"
        if hd <= 256 and hd % 8 == 0:
            return "flash"
        # head_dim > 256 (Gemma global layers): FA2 unsupported, but torch's
        # mem-efficient SDPA backend handles big heads at O(t). Only the plain
        # full-causal case goes there (per-document under packing for isolation);
        # windowed/softcap big-head stays eager.
        if meta["sliding_window"] <= 0 and not meta["softcap"]:
            return "sdpa"
        return "eager"

    def _build_pack_context(self, seg_ids, attention_mask, bsz, t, device):
        """Precompute the variable-length packing descriptor for the flash path.

        Returns ``{keep, cu_seqlens, max_seqlen}`` or ``None`` if there are no real
        tokens. ``keep`` ([b, t] bool) selects non-pad tokens; flattening the batch
        in row-major order yields one token stream whose per-document boundaries are
        ``cu_seqlens`` (int32, ``[num_docs + 1]`` cumulative lengths) -- exactly the
        input ``flash_attn_varlen_func`` wants. A document is a maximal run of equal
        ``seg_ids`` within a row (pads, which carry the last doc's seg id, are
        dropped by ``keep``); a row change also starts a new document, since seg ids
        are block-local (each packed sequence numbers its docs from 0)."""
        keep = (attention_mask.to(device) > 0) if attention_mask is not None \
            else torch.ones(bsz, t, dtype=torch.bool, device=device)
        seg = seg_ids.to(device)
        seg_flat = seg[keep]                                    # [total], row-major
        if seg_flat.numel() == 0:
            return None
        rows = torch.arange(bsz, device=device)[:, None].expand(bsz, t)[keep]
        new_doc = torch.ones_like(seg_flat, dtype=torch.bool)
        new_doc[1:] = (seg_flat[1:] != seg_flat[:-1]) | (rows[1:] != rows[:-1])
        doc_id = torch.cumsum(new_doc.long(), 0) - 1            # 0..num_docs-1
        counts = torch.bincount(doc_id)                        # tokens per document
        cu = torch.zeros(counts.numel() + 1, dtype=torch.int32, device=device)
        cu[1:] = torch.cumsum(counts, 0).to(torch.int32)
        return {"keep": keep, "cu_seqlens": cu, "max_seqlen": int(counts.max().item())}

    def describe_attn(self) -> str:
        """One-line summary of the attention plan for the loaded model + dtype, so
        a run can confirm flash/SDPA actually engage (vs a silent eager fallback)."""
        from collections import Counter
        # block.device may be a torch.device OR the string passed to load
        # ("cuda:0"); match the forward's intent (hidden lands on this device)
        # with a string test rather than a .type attribute that strings lack.
        dev = self._block_devices[0]
        is_cuda = "cuda" in str(dev)
        mem_eff = (self._flash_ok and is_cuda
                   and self.compute_dtype in (torch.float16, torch.bfloat16))
        counts = Counter(
            m["kind"] if m.get("kind", "attn") in ("gdn", "shortconv", "dsv4", "inkling", "hy4_mla")
            else self._attn_mode_for(m, mem_eff)
            for m in self._block_meta)
        plan = ", ".join(f"{counts[k]}×{k}" for k in
                         ("flash", "sdpa", "eager", "gdn", "shortconv", "dsv4", "inkling", "hy4_mla")
                         if counts[k])
        if self.layer_plan is not None and len(self.layer_plan) != len(self._block_meta):
            plan += f" ({len(self.layer_plan)} layer executions over the loop)"
        avail = "available" if _flash_attn_func() is not None else "NOT importable"
        why = "" if mem_eff else "  (eager: needs CUDA + fp16/bf16" + \
            ("" if self._flash_ok else " + flash_attn") + ")"
        line = f"attn: {plan}  [impl={self.attn_impl}, flash_attn {avail}]{why}"
        moe = [m for m in self._block_meta if m.get("mlp_kind") == "moe"]
        if moe:
            line += (f"  [moe: {len(moe)} layers x {moe[0]['num_experts']} experts, "
                     f"top-{moe[0]['num_experts_per_tok']}]")
        if counts["gdn"]:
            kda = any(m.get("kda") for m in self._block_meta if m.get("kind") == "gdn")
            fn_ok = (_fla_kda_fn() if kda else _fla_chunk_fn()) is not None
            gdn_fast = (is_cuda and self.attn_impl != "eager"
                        and self.compute_dtype in (torch.float16, torch.bfloat16)
                        and fn_ok)
            tag = "kda" if kda else "gdn"
            line += (f"  [{tag}: fla chunked kernel]" if gdn_fast
                     else f"  [{tag}: torch reference -- SLOW, install "
                          "flash-linear-attention + use bf16/fp16 CUDA]")
        vl = []
        if getattr(self, "has_mrope", False):
            vl.append("mrope")
        if getattr(self, "_deepstack", None):
            vl.append(f"deepstack after blocks {sorted(self._deepstack)}")
        if getattr(self, "_bidir_mm", False):
            vl.append("bidirectional image spans (eager attention on image batches)")
        if vl:
            line += "  [vision: " + ", ".join(vl) + "]"
        return line

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
        mm: Optional[dict] = None,
        mtp: bool = False,
    ):
        """Return final-norm hidden states ``[b, t, d]`` in fp32 -- the LM head's
        INPUT: on an arch with a head logit pre-scale (MuseGlimmer's
        ``output_multiplier``) that scalar is already folded in, so every head
        path can matmul this straight against the head weight. 1.0 everywhere
        else, so this is the plain final-norm output for every other base.

        ``seg_ids`` ([b, t]) enables sample packing: it marks each token's
        document within its packed sequence, so attention is restricted to the
        same document (flash-varlen via cu_seqlens on CUDA fp16/bf16; the
        block-diagonal eager/SDPA mask otherwise). ``position_ids`` must then be
        per-document resets (built by ``pack_examples`` / ``collate``).

        ``mm`` (``training.vision.build_mm_batch``) is the image splice for an
        image+text batch: the frozen vision features replace the token
        embeddings at the image positions (``index`` / ``embeds``), the
        deepstack maps are added after the blocks the arch marks
        (``deepstack``), and on a bidirectional-image arch the ``spans`` lift
        the causal mask inside each image. On an mRoPE tower ``position_ids``
        is then the 3-D ``[3, b, t]`` tensor (``vision.mrope_position_ids``).
        Not combinable with sample packing.

        ``mtp=True`` (an MTP head must be attached) ALSO runs the head on the
        trunk's output and returns ``(hidden, mtp_hidden)`` -- the head's own
        final-norm state, same shape/dtype contract, whose position ``i`` is the
        head's prediction of token ``i+1`` (see :meth:`_forward_mtp`). When
        nothing outside the head trains (``trunk_trainable()`` False) the trunk
        runs under ``no_grad``: no checkpointing, no saved activations -- it is
        a frozen feature extractor for the head."""
        if mtp and self.mtp is None:
            raise ValueError("forward(mtp=True) but no MTP head is attached")
        if mtp and mm is not None:
            raise ValueError("MTP head training is not supported on image batches (mm)")
        # R2-21: advance quant-aware noise tick BEFORE entering frozen-trunk
        # no_grad (so stage-2 --freeze-trunk MTP runs draw fresh noise per
        # micro-batch), and capture an immutable qa_tick to pin across both
        # forward and checkpoint recomputation.
        qa_state = getattr(self, "_qa_state", None)
        qa_tick: Optional[int] = None
        if qa_state is not None:
            if self.training and torch.is_grad_enabled() and not self._adapters_off:
                qa_state["tick"] += 1
            qa_tick = int(qa_state["tick"])
        trunk_grad = torch.is_grad_enabled() and not (mtp and not self.trunk_trainable())
        with _qa.pin_qa_tick(qa_state, qa_tick):
            with torch.set_grad_enabled(trunk_grad):
                hidden, ctx = self._forward_trunk(
                    input_ids, attention_mask, position_ids, seg_ids, mm,
                    qa_tick=qa_tick,
                )
            if not mtp:
                return hidden
            return hidden, self._forward_mtp(input_ids, ctx)

    def _embed(self, input_ids: torch.Tensor, device) -> torch.Tensor:
        """The token embedding as the trunk's first block sees it -- the frozen
        table (or the trainable ``embed_weight``) with the module's multiplier /
        normalize applied, plus the embedding LoRA shift -- on ``device`` in the
        compute dtype. NOT including the image splice or the MuseGlimmer
        embed_norm (those follow in ``_forward_trunk``). Shared by the trunk and
        the MTP head, which borrows the trunk's embedding at inference."""
        if self.embed_weight is not None and not self._adapters_off:
            # Trainable input embedding: lookup against the fp32 master weight,
            # then the same multiplier/normalize the frozen path applies.
            ew = self.embed_weight
            looked_up = F.embedding(input_ids.to(ew.device), ew)
            hidden = backbone.embed_apply(self.embed, looked_up).to(device).to(self.compute_dtype)
        else:
            hidden = backbone.embed_tokens(self.embed, input_ids).to(device).to(self.compute_dtype)

        # Embedding LoRA: add a rank-r, token-indexed shift to the (frozen) embedding
        # output. Only the rows for tokens present in the batch get a gradient (the
        # F.embedding lookup is sparse over a), so this is cheap. Added after the
        # base embed scaling; the from-zero B absorbs any constant factor, so this is
        # as expressive as adding before the scale. requires_grad carries back to a/b
        # (so the grad-checkpoint detach below leaves the path intact).
        if self.embed_lora_a is not None and not self._adapters_off:
            ea = self.embed_lora_a.to(self.compute_dtype)
            eb = self.embed_lora_b.to(self.compute_dtype)
            delta = F.embedding(input_ids.to(ea.device), ea) @ eb       # [b, t, hid]
            hidden = hidden + self._module_lora_scale * delta.to(hidden.device).to(hidden.dtype)

        # Trainable token rows: positions whose token is in the trained set take
        # the trained row (with the module's multiplier / normalize applied, like
        # the frozen path) instead of the frozen table's. masked_scatter is
        # differentiable w.r.t. the rows; the frozen lookup carries no grad.
        tr = getattr(self, "token_rows", None)
        if tr is not None and not self._adapters_off:
            rmap = self._token_row_map
            m = rmap[input_ids.to(rmap.device)]                        # [b, t] row idx / -1
            sel = m >= 0
            if bool(sel.any()):
                rows = backbone.embed_apply(self.embed, tr[m[sel]])     # [k, d] fp32
                rows = rows.to(hidden.device).to(hidden.dtype)
                hidden = hidden.masked_scatter(sel.to(hidden.device).unsqueeze(-1), rows)
            else:
                # No trained token in this batch: keep the rows on the graph so
                # every step touches the same trainable surface (0 grad).
                hidden = hidden + (tr.sum() * 0.0).to(hidden.device).to(hidden.dtype)
        return hidden


    def _run_with_qa_tick(self, qa_tick, fn, *args):
        with _qa.pin_qa_tick(getattr(self, "_qa_state", None), qa_tick):
            return fn(*args)

    def _ckpt_block(self, qa_tick, fn, *args):
        """Checkpoint one decoder block. On long sequences (>=65536 tokens)
        with sync activation offload, use ``_OffloadedCheckpointFn`` so each
        block's boundary ``hidden`` is explicitly offloaded to CPU RAM (and
        ``grad_out`` is parked during recompute) instead of staying pinned on
        GPU in ``use_reentrant=False`` closures."""
        _sync = getattr(self, "_sync_offloader", None)
        _off_thr = int(os.environ.get("EXL3_OFFLOAD_CKPT_TOKENS", "65536"))
        _h = args[2] if (len(args) >= 3 and torch.is_tensor(args[2])) else None
        if (
            _sync is not None
            and self.offload_activations
            and self.offload_mode == "sync"
            and _off_thr > 0
            and _h is not None
            and _h.dim() >= 2
            and _h.shape[1] >= _off_thr
        ):
            _dummy = torch.zeros(1, device=_h.device, requires_grad=True)
            _pre, _post = args[:2], args[3:]
            def _blk_fn(_hidden):
                with _qa.pin_qa_tick(getattr(self, "_qa_state", None), qa_tick):
                    return fn(*_pre, _hidden, *_post)
            return _OffloadedCheckpointFn.apply(_sync, _blk_fn, _h, None, _dummy)
        return torch.utils.checkpoint.checkpoint(
            self._run_with_qa_tick, qa_tick, fn, *args,
            use_reentrant=False,
        )

    def _run_block(self, meta, entry, hidden, position_ids, dev, ctx, ckpt, inst=0):
        """One decoder block (trunk or MTP head) on ``hidden``, dispatching on
        the block kind, with the attention backend / bias / packing descriptor
        drawn from the per-forward ``ctx`` (built by ``_forward_trunk``).
        ``inst``: the pass instance of a looped layer (Inkling2), 0 elsewhere."""
        qa_tick = ctx.get("qa_tick")
        if meta.get("kind", "attn") == "inkling":
            # Inkling2 block: its own eager attention (relative bias + sink,
            # no flash kernel for this form), block-state residual sites.
            am = ctx.get("attention_mask")
            if ckpt:
                return self._ckpt_block(
                    qa_tick, self._inkling_forward,
                    meta, entry, hidden, position_ids, am, inst,
                )
            return self._run_with_qa_tick(
                qa_tick, self._inkling_forward, meta, entry, hidden, position_ids, am, inst)
        if meta.get("kind", "attn") == "gdn":
            # GatedDeltaNet block: no RoPE, no attention bias, no packing
            # (packing is rejected up front -- the recurrence would carry
            # state across packed document boundaries).
            if ckpt:
                return self._ckpt_block(
                    qa_tick, self._gdn_forward,
                    meta, entry, hidden,
                )
            return self._run_with_qa_tick(qa_tick, self._gdn_forward, meta, entry, hidden)
        if meta.get("kind", "attn") == "hy4_mla":
            # Hy4 Flash block: eager gated MLA with a sink logit.
            am = ctx.get("attention_mask")
            ids = ctx.get("input_ids")
            if ckpt:
                return self._ckpt_block(
                    qa_tick, self._hy4_mla_forward,
                    meta, entry, hidden, position_ids, am, ids,
                )
            return self._run_with_qa_tick(
                qa_tick, self._hy4_mla_forward, meta, entry, hidden, position_ids, am, ids)
        if meta.get("kind", "attn") == "dsv4":
            # DeepSeek-V4 block: its own sliding / compressed / sink attention
            # (eager; no flash kernel for this form), hash-MoE by token id.
            am = ctx.get("attention_mask")
            ids = ctx.get("input_ids")
            if ckpt:
                return self._ckpt_block(
                    qa_tick, self._dsv4_forward,
                    meta, entry, hidden, position_ids, am, ids,
                )
            return self._run_with_qa_tick(
                qa_tick, self._dsv4_forward, meta, entry, hidden, position_ids, am, ids)
        if meta.get("kind", "attn") == "shortconv":
            # ShortConv block (LFM2): causal conv, no RoPE, no
            # attention bias, no packing (rejected up front).
            if ckpt:
                return self._ckpt_block(
                    qa_tick, self._shortconv_forward,
                    meta, entry, hidden,
                )
            return self._run_with_qa_tick(qa_tick, self._shortconv_forward, meta, entry, hidden)
        mode = self._attn_mode_for(meta, ctx["mem_eff"])
        # eager: seg-aware additive bias. flash + sdpa both isolate
        # documents via pack_ctx (cu_seqlens for flash-varlen; per-
        # document SDPA loop for big-head), and DSAIndexer sparse attention
        # past its token budget uses gathered indices, so none of them build
        # the [t, t] bias.
        dsa_idx = meta.get("dsa_indexer")
        use_dsa_sparse = (
            dsa_idx is not None and hidden.shape[1] > int(dsa_idx.sparse_threshold())
        )
        attn_bias = (
            ctx["get_bias"](meta["sliding_window"], dev)
            if (mode == "eager" and not use_dsa_sparse) else None
        )
        pack_ctx = ctx["pack_ctx"]
        pack = pack_ctx if (mode in ("flash", "sdpa") and pack_ctx is not None) else None
        if ckpt:
            return self._ckpt_block(
                qa_tick, self._block_forward,
                meta, entry, hidden, position_ids, attn_bias,
                mode, pack,
            )
        return self._run_with_qa_tick(
            qa_tick, self._block_forward, meta, entry, hidden, position_ids, attn_bias, mode, pack)

    def _ple_forward(self, pe, streams, emb, keep=None):
        """The differentiable half of a PLE layer (``training.ple``) on the
        stream stack, given the frozen n-gram embedding ``emb``. ``keep``
        ``[b, t]`` zeroes the delta on rows the layer leaves untouched (Hy4
        Engram: rows holding ``off_token_id``)."""
        delta = ple_delta(streams, emb, pe.spec, pe.key_proj, pe.value_proj,
                          self._norm, self.compute_dtype)
        if keep is not None:
            delta = delta * keep.to(device=delta.device, dtype=delta.dtype)[:, :, None, None]
        return streams + delta

    def _ngram_slot_lookup(self, uids: torch.Tensor) -> torch.Tensor:
        """Table row ids (any shape, CPU) -> slot in ``ngram_rows`` on the PLE
        device, -1 where the id is not a trained row."""
        return _row_slots(uids.to(self._ngram_uids_dev.device), self._ngram_uids_dev)

    def _ngram_rows_add(self, mod, emb: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """The frozen n-gram embedding ``[b, t, H * hd]`` plus the trained row
        deltas (``train_ngram_rows``) at every position / head whose hashed
        row is a trained slot; rows outside the set (an eval batch, a token
        pair the training set never had) stay frozen. The delta is on the
        graph -- the only path a gradient reaches ``ngram_rows`` through. A
        batch that touches no trained row still returns ``emb`` on the graph
        (a zero contribution), so every step has the rows' gradient defined.
        Off (pure frozen lookup) when the adapters are disabled (the DPO / KTO
        reference forward)."""
        rows = getattr(self, "ngram_rows", None)
        if rows is None or self._adapters_off:
            return emb
        b, t, _ = emb.shape
        uids = backbone.ple_ngram_ids(mod, input_ids)                     # [b, t, H] CPU
        H = uids.shape[-1]
        hd = rows.shape[1]
        assert emb.shape[-1] == H * hd, \
            f"n-gram embedding width {emb.shape[-1]} != {H} heads x {hd}"
        slots = self._ngram_slot_lookup(uids).to(rows.device)              # [b, t, H]
        hit = slots >= 0
        if not bool(hit.any()):
            return emb.float() + rows.sum() * 0.0
        base = emb.float().view(b, t, H, hd)
        with torch.no_grad():
            # Stats: remember |base row| of every slot seen (exact, no table read).
            bn = self._ngram_base_norm
            if bn is not None:
                sel = slots[hit]
                bn[sel] = base[hit].norm(dim=-1).to(bn.dtype)
        delta = rows[slots.clamp_min(0)] * hit.unsqueeze(-1).to(rows.dtype)  # [b, t, H, hd]
        return (base + delta.to(base.dtype)).view(b, t, H * hd).to(emb.device)

    @torch.no_grad()
    def init_ngram_rows(self, examples, max_rows: int | None = None,
                        extra_uids: Optional[torch.Tensor] = None) -> int:
        """
        Allocate the trained n-gram row deltas (``train_ngram_rows``): hash
        every example's ``input_ids`` through the PLE layer's own n-gram
        hashing (the ids the forward will gather), take the unique table rows
        (plus ``extra_uids``: the rows of a resumed adapter, and any pending
        ``load_adapter`` rows), and create one zero-initialized fp32 delta
        row per table row -- ``[N, head_dim]`` on the PLE device, in the
        rows' own no-weight-decay param group. Call AFTER the examples are
        final (packed) and BEFORE the optimizer is built. ``max_rows`` bounds
        N (param + grad + Adam moments = 16 bytes per row element). Returns N.
        """
        if not self.train_ngram_rows:
            raise ValueError("init_ngram_rows without train_ngram_rows")
        if self.ngram_rows is not None:
            raise ValueError("ngram rows are already allocated")
        (bi, mod), = self._ple_modules.items()
        pe = self._ple[str(bi)]
        table = backbone.ple_ngram_table(mod)
        parts = []
        for ex in examples:
            ids = ex["input_ids"] if isinstance(ex, dict) else ex
            ids = torch.as_tensor(ids, dtype=torch.long).view(1, -1)
            parts.append(backbone.ple_ngram_ids(mod, ids).reshape(-1).unique())
        if extra_uids is not None:
            parts.append(torch.as_tensor(extra_uids, dtype=torch.long).reshape(-1))
        if self._ngram_pending is not None:
            parts.append(self._ngram_pending[0].reshape(-1))
        uids = torch.cat(parts).unique() if parts else torch.zeros(0, dtype=torch.long)
        n = int(uids.numel())
        if n == 0:
            raise ValueError("train_ngram_rows: the training set hashes to no n-gram rows")
        if max_rows is not None and n > max_rows:
            raise ValueError(
                f"train_ngram_rows: the training set touches {n:,} n-gram table rows, "
                f"over the cap of {max_rows:,} (ngram_rows_max). Each row costs "
                f"{16 * table.head_dim} bytes of VRAM with AdamW (fp32 delta + grad + "
                f"two moments); raise the cap, shrink the set, or use an 8-bit optimizer.")
        hd = int(table.head_dim)
        self.ngram_uids = uids
        self._ngram_uids_dev = uids.to(pe.device)
        self.ngram_rows = nn.Parameter(torch.zeros(n, hd, dtype=torch.float32, device=pe.device))
        self._ngram_base_norm = torch.zeros(n, dtype=torch.float32, device=pe.device)
        pe.ngram_rows = self.ngram_rows
        if self._ngram_pending is not None:
            p_uids, p_delta = self._ngram_pending
            self._ngram_pending = None
            slots = self._ngram_slot_lookup(p_uids)
            assert bool((slots >= 0).all()), "pending n-gram rows not in the allocated set"
            self.ngram_rows.data[slots] = p_delta.to(self.ngram_rows.dtype).to(pe.device)
        return n

    @torch.no_grad()
    def ngram_row_stats(self) -> Optional[dict]:
        """Trained n-gram rows: how many slots exist / were seen by a forward
        / have moved, and the relative delta ``|delta| / |base row|`` (mean and
        max over the moved rows). None without trained rows."""
        rows = getattr(self, "ngram_rows", None)
        if rows is None:
            return None
        d = rows.detach().float()
        dn = d.norm(dim=-1)
        moved = dn > 0
        bn = self._ngram_base_norm
        seen = bn > 0
        rel = dn[moved & seen] / bn[moved & seen].clamp_min(1e-12)
        return {
            "rows": int(d.shape[0]),
            "seen": int(seen.sum()),
            "moved": int(moved.sum()),
            "rel_move_mean": float(rel.mean()) if rel.numel() else 0.0,
            "rel_move_max": float(rel.max()) if rel.numel() else 0.0,
            "delta_norm_mean": float(dn[moved].mean()) if bool(moved.any()) else 0.0,
        }

    @torch.no_grad()
    def ple_param_stats(self) -> list[dict]:
        """Per fully-trained PLE tensor (``train_ple``): relative move from its
        loaded value, ``|w - w0| / |w0|`` (a zero-init norm weight reads its
        absolute move instead, marked ``abs``)."""
        out = []
        for name, prm in self.ple_named_parameters():
            w0 = self._ple_init.get(name)
            if w0 is None:
                continue
            w = prm.detach().float().cpu().reshape(-1)
            w0 = w0.reshape(-1)
            n0 = float(w0.norm())
            mv = float((w - w0).norm())
            out.append({"tensor": name, "rel_move": mv / n0 if n0 > 0 else mv,
                        "abs": n0 == 0.0})
        return out

    def ple_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """``(checkpoint tensor name, Parameter)`` of the fully-trained PLE
        tensors (``train_ple``); [] otherwise."""
        out = []
        for pe in getattr(self, "_ple", {}).values():
            pd = getattr(pe, "ple_params", None)
            if pd is None:
                continue
            for k, prm in pd.items():
                out.append((k.replace("/", "."), prm))
        return out

    def ple_parameters(self) -> list[nn.Parameter]:
        return [p for _, p in self.ple_named_parameters() if p.requires_grad]

    def ngram_row_parameters(self) -> list[nn.Parameter]:
        """The trained n-gram row deltas (``train_ngram_rows``), once allocated."""
        r = getattr(self, "ngram_rows", None)
        return [r] if r is not None and r.requires_grad else []

    def _run_ple(self, bi, pe, streams, input_ids, ckpt):
        """One PLE layer: the frozen n-gram lookup OUTSIDE the checkpoint (host
        hashing + table gather; no grad, and not worth redoing in the
        recompute), then the differentiable projections / gate / conv under
        the same checkpointing as a block."""
        mod = self._ple_modules[bi]
        emb = backbone.ple_ngram_embed(mod, input_ids)
        emb = emb.to(streams.device)
        emb = self._ngram_rows_add(mod, emb, input_ids)
        off = pe.spec.get("off_token_id")
        keep = None
        if off is not None and bool((input_ids == off).any()):
            keep = (input_ids != off).float()
        if ckpt:
            return torch.utils.checkpoint.checkpoint(
                self._ple_forward, pe, streams, emb, keep, use_reentrant=False)
        return self._ple_forward(pe, streams, emb, keep)

    def _forward_trunk(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
        mm: Optional[dict] = None,
        qa_tick: Optional[int] = None,
    ):
        """The trunk half of :meth:`forward`: returns ``(hidden, ctx)`` where
        ``hidden`` is the (head-pre-scaled) final-norm state and ``ctx`` the
        per-forward attention context (positions, mask, packing descriptor,
        bias builder, the UNSCALED final-norm state) that the MTP head's
        forward consumes."""
        # If called directly (bypassing forward()), preserve QA tick behavior.
        qa_state = getattr(self, "_qa_state", None)
        if qa_tick is None and qa_state is not None:
            if self.training and torch.is_grad_enabled() and not self._adapters_off:
                qa_state["tick"] += 1
            qa_tick = int(qa_state["tick"])
        if seg_ids is not None and (getattr(self, "has_gdn", False)
                                    or getattr(self, "has_shortconv", False)
                                    or getattr(self, "has_ple", False)
                                    or getattr(self, "has_dsv4", False)
                                    or getattr(self, "has_inkling", False)):
            raise ValueError(
                "sample packing (seg_ids) is not supported on GatedDeltaNet / "
                "ShortConv / PLE / DeepSeek-V4 / Inkling2 models: the recurrence, causal conv, "
                "n-gram history and compressed-window entries would carry state "
                "across packed document boundaries. Train unpacked (drop --pack).")
        if mm is not None and seg_ids is not None:
            raise ValueError("image batches (mm) cannot be sample-packed (seg_ids)")
        # QSA sparse attention (Qwen3.8-Flash-Next): the native forward attends
        # densely, which the inference forward also does up to the indexer's
        # sparse threshold; beyond it inference attends sparsely and the two
        # diverge, so refuse rather than train a forward that doesn't reproduce.
        if self.qsa_threshold is not None and input_ids.shape[1] > self.qsa_threshold:
            raise ValueError(
                f"sequence length {input_ids.shape[1]} exceeds the QSA dense "
                f"threshold ({self.qsa_threshold}): the inference forward attends "
                f"sparsely past it and the native forward (dense) would not "
                f"reproduce. Use --seq-len <= {self.qsa_threshold}.")
        # Image batch: only counts when at least one image token is present.
        has_img = mm is not None and bool((mm["index"] >= 0).any())
        # Bidirectional image spans (Gemma4) need the explicit [t, t] mask, so
        # such a batch runs every attention block on the eager path.
        bidir = (has_img and getattr(self, "_bidir_mm", False)
                 and bool((mm["spans"] >= 0).any()))
        bsz, t = input_ids.shape
        # Under a layer-autosplit load each block lives on its own device; the
        # hidden state is migrated across boundaries below (mirroring exllamav3's
        # forward_ls). Start on the first block's device. The embedding is loaded
        # on CPU (prefer_cpu); backbone.embed_tokens runs the lookup there.
        first_device = self._block_devices[0]
        hidden = self._embed(input_ids, first_device)

        # Image splice: the frozen vision features take the image positions,
        # AFTER the text embedding scaling and adapters (they are never scaled
        # or adapted -- modules.Embedding inserts them raw after scaling the
        # standard rows) and BEFORE any embedding norm (module order).
        if has_img:
            mm = vision.move_mm(mm, first_device)
            hidden = vision.splice_embeddings(hidden, mm)

        # Norm on the embeddings (MuseGlimmer embed_norm), when the arch has one.
        # AFTER the embedding adapters, mirroring the module order: the adapter
        # replaces/shifts the Embedding's output, and the norm module then runs on
        # whatever the Embedding emitted.
        if self.embed_norm_spec is not None:
            hidden = self._norm(hidden, self.embed_norm_spec)

        # Stream-stack residual (Qwen3.8-Flash-Next): ExpandStreams broadcasts
        # the embedding into hc_mult fp32 streams [b, t, H, d]; the blocks'
        # hyper-connection sites mix / inject them from here on, and the
        # final mixer collapses them below. Kept fp32 like inference (only
        # the sublayer inputs/outputs are in the compute dtype).
        if self.hc_mult:
            hidden = expand_streams(hidden, self.hc_mult)
        # Block attention residuals (Inkling2): the fp32 block-state stack,
        # the state in slot 0; the blocks' sites mix / update it and the final
        # collapse below turns it back into the head's [b, t, d] input.
        if self.res_max_blocks:
            hidden = ink.expand_block_states(hidden, self.res_max_blocks)

        if attention_mask is not None:
            attention_mask = attention_mask.to(first_device)
        if seg_ids is not None:
            seg_ids = seg_ids.to(first_device)
        if position_ids is None:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.clamp_min(0)
            else:
                position_ids = torch.arange(t, device=first_device).unsqueeze(0).expand(bsz, t)
        elif position_ids.dim() == 3:
            assert position_ids.shape == (3, bsz, t), \
                f"3-D (mRoPE) position_ids must be [3, b, t], got {tuple(position_ids.shape)}"
        position_ids = position_ids.to(first_device)

        # Gradient checkpointing needs at least one input that requires grad. With
        # a frozen embedding the hidden state doesn't, so detach to a leaf and flag
        # it (no gradient is lost: the embedding is frozen). But when the embedding
        # is TRAINABLE, hidden already requires grad and carries the path back to
        # embed_weight -- detaching would sever it, so only detach when needed.
        # (Under no_grad -- eval, or a frozen trunk feeding the MTP head --
        # there is nothing to checkpoint: skip the recompute machinery.)
        ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        # Memory-efficient attention is used only on CUDA in fp16/bf16 (the kernels
        # need both); fp32 / CPU / gradcheck fall back to eager. The mode is chosen
        # PER BLOCK because Gemma mixes head sizes: FA2 (head_dim <= 256) covers the
        # sliding/full layers, SDPA's mem-efficient backend covers head_dim > 256
        # full-causal layers at O(t) (per-document under packing for isolation),
        # and eager is the fallback. Only eager blocks build the [t, t] bias --
        # flash and sdpa both isolate documents via the packing descriptor instead.
        mem_eff = (self._flash_ok and hidden.is_cuda
                   and self.compute_dtype in (torch.float16, torch.bfloat16)
                   and not bidir)

        # Attention bias per (window, device). Built for eager blocks (always) and,
        # under packing, also for SDPA big-head blocks (which take an explicit
        # block-diagonal mask). Gemma alternates sliding/full layers, so each
        # distinct window needs its own mask; plain archs have a single window (-1).
        # When packing, the bias is seg-aware (block-diagonal). Cached per key.
        bias_cache: dict = {}

        def get_bias(window, dev):
            key = (int(window), str(dev))
            b = bias_cache.get(key)
            if b is None:
                am = attention_mask.to(dev) if attention_mask is not None else None
                sg = seg_ids.to(dev) if seg_ids is not None else None
                sp = mm["spans"].to(dev) if bidir else None
                b = self._attn_bias(am, t, dev, torch.float32, window, seg_ids=sg,
                                    bidir_spans=sp)
                bias_cache[key] = b
            return b

        # Sample-packing context for the flash-varlen path: flatten the batch's
        # non-pad tokens into one stream and mark per-document boundaries with
        # cu_seqlens, so flash isolates documents with NO [t,t] mask. Built once
        # (constant across layers); only needed when flash actually runs (CUDA
        # fp16/bf16). On CPU/fp32 the eager block-diagonal bias handles packing.
        pack_ctx = self._build_pack_context(seg_ids, attention_mask, bsz, t,
                                            first_device) if (seg_ids is not None
                                                              and mem_eff) else None
        # The per-forward attention context, shared with the MTP head's blocks
        # (same mask, positions, packing and backend selection as the trunk's).
        ctx = {"mem_eff": mem_eff, "get_bias": get_bias, "pack_ctx": pack_ctx,
               "attention_mask": attention_mask, "seg_ids": seg_ids,
               # DeepSeek-V4: hash-MoE layers route by token id; the DSV4
               # block forward also builds its own window masks.
               "input_ids": input_ids, "qa_tick": qa_tick}

        # Activation offload: park the (grad-checkpointed) block-boundary activations
        # saved for backward in CPU RAM, trading CPU<->GPU copies for GPU memory.
        # Only meaningful with checkpointing on CUDA; wraps just the block loop (the
        # final norm/head stay GPU-resident). "async" (default) double-buffers the
        # copies on a side stream so they overlap compute (training.offload);
        # "sync" is torch's blocking save_on_cpu, kept for A/B + retain_graph.
        offload = (self.offload_activations and ckpt and "cuda" in str(first_device))
        if not offload:
            save_ctx = contextlib.nullcontext()
        elif self.offload_mode == "async":
            if self._offloader is None:
                from .offload import AsyncActivationOffload
                self._offloader = AsyncActivationOffload()
            save_ctx = self._offloader
        else:
            if getattr(self, "_sync_offloader", None) is None:
                from .offload import SyncDiskSpillOffload
                self._sync_offloader = SyncDiskSpillOffload()
            save_ctx = self._sync_offloader.hooks()
        cur_device = first_device
        ple_entries = getattr(self, "_ple", {})
        plan = self.layer_plan if self.layer_plan is not None \
            else [(i, 0) for i in range(len(self.blocks))]
        # Adaptive 2-level (sqrt-L) gradient checkpointing for ultra-long
        # sequences (e.g. NemoChonk 3-stream fp32 WideResidual >45k tokens)
        # where 40 saved block boundaries would otherwise blow past host RAM.
        _two_lvl_gib = float(os.environ.get("EXL3_TWO_LEVEL_CKPT_GIB", "64"))
        _est_bytes = len(plan) * hidden.numel() * hidden.element_size()
        _single_dev = all(d == cur_device for d in self._block_devices)
        _use_two_lvl = (
            offload and ckpt and self.offload_mode == "sync"
            and _two_lvl_gib > 0 and _est_bytes > int(_two_lvl_gib * (1 << 30))
            and _single_dev and not ple_entries and not has_img
            and self._collect_spec is None and len(plan) >= 8
        )
        if _use_two_lvl:
            _seg = max(2, int(round(len(plan) ** 0.5)))
            _dummy = torch.zeros(1, device=cur_device, requires_grad=True)
            # Shallow copy of ctx before trunk_state is ever attached, so
            # _run_seg's closure cannot form a C++/Python autograd reference
            # cycle through ctx["trunk_state"].
            _seg_ctx = dict(ctx)
            _outer_hb = [hidden]
            del hidden
            for _s in range(0, len(plan), _seg):
                _chunk = plan[_s:_s + _seg]
                def _run_seg(_h, _chunk=_chunk):
                    _recomp = torch.is_grad_enabled()
                    _seg_hb = [_h]
                    del _h
                    for _bi, _inst in _chunk:
                        _meta = self._block_meta[_bi]
                        _entry = self.blocks[_bi]
                        _dev = self._block_devices[_bi]
                        _seg_hb.append(self._run_block(
                            _meta, _entry, _seg_hb.pop(), position_ids, _dev, _seg_ctx, _recomp, _inst
                        ))
                    return _seg_hb.pop()
                _outer_hb.append(_OffloadedCheckpointFn.apply(
                    self._sync_offloader, _run_seg, _outer_hb.pop(), None, _dummy
                ))
            hidden = _outer_hb.pop()
        else:
          if ckpt and not hidden.requires_grad:
              hidden = hidden.detach().requires_grad_(True)
          with save_ctx:
            for ei, (bi, inst) in enumerate(plan):
                meta, entry, dev = self._block_meta[bi], self.blocks[bi], self._block_devices[bi]
                # PLE layer (Qwen3.8-Flash-Next): the hashed n-gram injection
                # that sits in front of this block in the inference module
                # list -- streams <- streams + ple(streams, ids). Runs on the
                # layer's own device (mirroring the module order under a
                # layer-split load); the block below then migrates as usual.
                if str(bi) in ple_entries:
                    pe = ple_entries[str(bi)]
                    if pe.device != cur_device:
                        hidden = backbone.to_device(hidden, pe.device)
                        # R2-27: migrate position_ids alongside hidden on split-GPU
                        # PLE transitions so the following block on pe.device sees
                        # position_ids on the same device.
                        position_ids = backbone.to_device(position_ids, pe.device)
                        cur_device = pe.device
                    hidden = self._run_ple(bi, pe, hidden, input_ids, ckpt)
                # Cross the device boundary if this block sits on another card. All
                # no-ops under a single-device load (dev == cur_device throughout).
                if dev != cur_device:
                    hidden = backbone.to_device(hidden, dev)
                    position_ids = backbone.to_device(position_ids, dev)
                    cur_device = dev
                hidden = self._run_block(meta, entry, hidden, position_ids, dev, ctx, ckpt, inst)
                # Deepstack (Qwen3-VL / Qwen3.5-VL): the vision tower's
                # intermediate feature map for this depth is added onto the
                # image positions after the block -- the DeepstackEmbed module
                # that follows this block in the inference module list. No-op
                # on a text batch.
                if has_img and bi in self._deepstack:
                    hidden = vision.add_deepstack(hidden, mm, self._deepstack[bi])
                # EBFT feature taps: stash the residual stream after selected
                # blocks (see collect_hidden). The stream is the raw pre-norm
                # residual, matching HF's output_hidden_states[bi+1] convention
                # that the EBFT reference implementation reads its features from.
                if self._collect_spec is not None:
                    want, pos = self._collect_spec
                    # R2-28: use execution coordinate (ei) for looped decoders
                    # (Inkling2 layer_plan) consistently with feature_block_indices.
                    coord = ei if self.layer_plan is not None else bi
                    if coord in want:
                        # Stream stack: tap the stream MEAN, the collapsed
                        # hidden state the inference block exports.
                        h = hidden.detach().float()
                        if h.dim() == 4 and self.res_max_blocks:
                            h = h[:, :, ink.SLOT_STATE]     # the running state
                        elif h.dim() == 4:
                            h = streams_mean(h)
                        if pos is not None:
                            p = pos.to(h.device).unsqueeze(-1).expand(-1, -1, h.shape[-1])
                            h = h.gather(1, p)
                        self.collected[coord] = h

        # Final norm + head live on the output device (the last split device).
        # Return fp32 hidden so the head / cross-entropy path keeps its existing
        # dtype contract (the per-block residual stream above is bf16, but this is a
        # single [b, t, d] tensor, so the fp32 cast here is negligible).
        if self.res_output_spec is not None:
            # Final collapse of the block-state stack (the AttnResidual module
            # in front of the final norm), on that module's own device.
            hidden = backbone.to_device(hidden, self.res_output_device)
            hidden = ink.collapse(hidden, self.res_output_spec)
        hidden = backbone.to_device(hidden, self.device)
        hh_spec = getattr(self, "hyper_head_spec", None)   # getattr: headless test nets
        if hh_spec is not None:
            # mHC HyperHead: collapse the stream stack (fp32, as the inference
            # module emits it) into the final norm's input.
            hidden = mhc_head(hidden, hh_spec)
        wr_spec = getattr(self, "wide_readout_spec", None)
        if wr_spec is not None:
            # Wide Residual readout (NemoChonk): the static read of the stream
            # stack, fp32, into the final norm.
            hidden = wide_read(hidden, wr_spec)
        if self.final_mixer_spec is not None:
            # Final GatedResidual mixer (no inject): collapse the stream stack
            # into the head's [b, t, d] input, rounded to the compute dtype as
            # the inference mixer's half output store is, then fp32 like the
            # final-norm path below.
            hidden = gated_residual_mix(hidden, self.final_mixer_spec)[1]
            hidden = hidden.to(self.compute_dtype).float()
        else:
            hidden = self._norm(hidden, self.final_norm_spec).float()
        # The raw final-norm state is what the MTP head consumes (inference
        # exports exactly this module's output as target_hidden), BEFORE the
        # head pre-scale below.
        if self.mtp is not None:
            ctx["trunk_state"] = hidden
        ctx["position_ids"] = position_ids
        # Head logit pre-scale (MuseGlimmer output_multiplier), folded into the
        # head INPUT: inference computes `logits = (head(x) [+ lora]) * pre_scale`
        # before the softcap, and the native head is a bias-free `x @ W` (+ a
        # low-rank delta, also linear in x), so scaling x here is exactly the same
        # logits. Done at the single point every head path reads -- materialized
        # logits(), the trainable/LoRA head, both fused-CE heads, and the EBFT
        # sampler all take their hidden state from this return. 1.0 -> no-op.
        if self.head_pre_scale != 1.0:
            hidden = hidden * self.head_pre_scale
        return hidden, ctx

    def _forward_mtp(self, input_ids: torch.Tensor, ctx: dict) -> torch.Tensor:
        """The MTP head's differentiable forward, reproducing the inference
        draft path (``Qwen3_5MTPInputLayer.forward`` + the generator's
        prefill wiring in ``job.py``) over a whole sequence at once:

        * position ``i`` pairs token ``i``'s embedding with the trunk's
          final-norm state at ``i-1`` -- the state that PRODUCED token ``i`` --
          and predicts token ``i+1``; the generator feeds exactly this
          ``cat(carry, target_hidden[:, :-1])`` shift, with a zero carry at the
          very first position (and here at every packed document start);
        * each half is RMS-normed by its own pre-fc norm, the two are
          concatenated ``[embedding | state]`` and projected by ``fc``
          (``2d -> d``), which is the head's residual-stream input;
        * the head's block(s) run at the trunk's position ids (the draft cache
          continues the trunk's positions) with the same mask / packing, then
          its own final norm. The trunk's LM head (borrowed at inference via
          ``attach_to``) turns the result into logits, so the returned state
          follows :meth:`forward`'s contract (fp32, head pre-scale folded in)
          and every head-loss path applies unchanged with ``shift=True``.

        The embedding is the trunk's, adapters included (``_embed``): at
        inference the head reads the attached model's embedding module."""
        dev = self._mtp_device
        state = ctx["trunk_state"]                                  # [b, t, d] fp32
        b, t, d = state.shape
        h = backbone.to_device(state, dev).to(self.compute_dtype)
        prev = torch.cat([h.new_zeros(b, 1, d), h[:, :-1]], dim=1)  # state i-1 at i
        seg_ids = ctx["seg_ids"]
        if seg_ids is not None:
            # Packed documents: each starts from a zero carry like a fresh
            # sequence, never from the previous document's last state.
            seg = seg_ids.to(dev)
            start = torch.ones(b, t, dtype=torch.bool, device=dev)
            start[:, 1:] = seg[:, 1:] != seg[:, :-1]
            prev = prev.masked_fill(start.unsqueeze(-1), 0)
        y = self._norm(prev, self.mtp.norm_hidden_spec)
        e = self._norm(self._embed(input_ids, dev), self.mtp.norm_embed_spec)
        x = self.mtp.fc(torch.cat([e, y], dim=-1))
        # Same checkpointing contract as the trunk: the checkpointed block
        # needs an input that requires grad; with a frozen trunk + frozen fc
        # nothing upstream does, so detach to a leaf (no gradient is lost).
        ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if ckpt and not x.requires_grad:
            x = x.detach().requires_grad_(True)
        position_ids = backbone.to_device(ctx["position_ids"], dev)
        for meta, entry in zip(self._mtp_block_meta, self.mtp.blocks):
            x = self._run_block(meta, entry, x, position_ids, dev, ctx, ckpt)
        x = self._norm(x, self.mtp.final_norm_spec).float()
        if self.head_pre_scale != 1.0:
            x = x * self.head_pre_scale
        return x

    # --- heads -------------------------------------------------------------

    def logical_vocab_size(self) -> Optional[int]:
        """Unpadded logical vocabulary width when the LM head has padded
        output columns (e.g. EXL3 ``pad_to=128``), else ``None`` (M03)."""
        lm_head = getattr(self, "lm_head", None)
        if lm_head is None:
            return None
        v_pad = int(getattr(lm_head, "out_features", 0) or 0)
        if v_pad <= 0:
            return None
        v_real = getattr(lm_head, "out_features_unpadded", None)
        if v_real is None:
            model = getattr(self, "model", None)
            cfg = getattr(model, "config", None) if model is not None else None
            if cfg is not None:
                v_real = (getattr(cfg, "unpadded_vocab_size", None)
                          or getattr(cfg, "vocab_size", None))
        if v_real is not None and 0 < int(v_real) < v_pad:
            return int(v_real)
        return None

    def lm_head_weight_fn(self) -> Callable[[], torch.Tensor]:
        """Frozen LM-head weight closure in ``[hidden, vocab]`` orientation."""
        return backbone.head_weight_closure(self.lm_head)

    def logits(self, input_ids: torch.Tensor,
               attention_mask: Optional[torch.Tensor] = None,
               position_ids: Optional[torch.Tensor] = None,
               seg_ids: Optional[torch.Tensor] = None,
               mm: Optional[dict] = None) -> torch.Tensor:
        """Materialize full logits ``[b, t, vocab]`` (validation / small batches)."""
        hidden = self.forward(input_ids, attention_mask, position_ids, seg_ids, mm=mm)
        return self._head_logits(hidden)

    def mtp_logits(self, input_ids: torch.Tensor,
                   attention_mask: Optional[torch.Tensor] = None,
                   position_ids: Optional[torch.Tensor] = None,
                   seg_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Materialize the MTP head's logits ``[b, t, vocab]`` through the
        (borrowed) LM head: position ``i`` is the head's draft for token
        ``i+1`` -- the validate gate compares this against the inference draft
        forward. Frozen head only (the LoRA/trainable-head deltas are a
        training-loss concern; see ``_head_loss``)."""
        _, mtp_hidden = self.forward(input_ids, attention_mask, position_ids, seg_ids,
                                     mtp=True)
        return self._head_logits(mtp_hidden)

    def _effective_head_weight(self) -> torch.Tensor:
        """Shared effective LM-head weight ``[hidden, vocab]`` (R2-30/R2-31):
        returns the tied ``embed_weight.t()`` when ``_tied_embed_head`` is on,
        the separate ``head_weight`` when ``train_head`` is on, or the frozen
        base head weight otherwise (never mutating inference tensors)."""
        if not getattr(self, "_adapters_off", False):
            if getattr(self, "_tied_embed_head", False) and self.embed_weight is not None:
                return self.embed_weight.t()
            if getattr(self, "train_head", False) and self.head_weight is not None:
                return self.head_weight
        return self.lm_head_weight_fn()()

    def _head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Shared effective LM-head projection (R2-31): applies ``train_head``
        (including tied ``embed_weight``), ``lora_head``, ``head_token_rows``,
        and ``final_softcap`` consistently with ``_head_loss``."""
        adapters_on = not getattr(self, "_adapters_off", False)
        has_head_overlay = adapters_on and (
            getattr(self, "train_head", False)
            or getattr(self, "lora_head", False)
            or getattr(self, "head_token_rows", None) is not None
        )
        if not has_head_overlay and self.head_vocab_chunk > 0 and self._head_slice is not None:
            # --head-vocab-chunk: reconstruct the head in vocab-column tiles, as
            # the chunked CE does, so the full [hidden, vocab] weight + its fp32
            # upcast is never held at once (~20 GB for a 16k x 128k head).
            slice_fn, vocab_size, granularity = self._head_slice
            vc = max(granularity, (self.head_vocab_chunk // granularity) * granularity)
            parts = []
            for a in range(0, vocab_size, vc):
                w = slice_fn(a, min(vc, vocab_size - a))
                parts.append(backbone.to_device(hidden, w.device).to(w.dtype) @ w)
                del w
            logits = torch.cat(parts, dim=-1)
        else:
            w = self._effective_head_weight()
            if torch.is_inference(w):
                w = w.clone()
            h_dev = backbone.to_device(hidden, w.device)
            logits = h_dev.to(w.dtype) @ w
            if adapters_on and getattr(self, "lora_head", False):
                ha = self.head_lora_a.to(w.device)
                hb = self.head_lora_b.to(w.device)
                delta = ((h_dev.to(ha.dtype) @ ha) @ hb) * self._module_lora_scale
                logits = logits.float() + delta.float()
            htr = getattr(self, "head_token_rows", None) if adapters_on else None
            if htr is not None:
                tids = self.token_ids.to(w.device)
                htr_d = htr.to(w.device)
                logits = logits.float().clone()
                logits[..., tids] = h_dev.float() @ htr_d.float().t()
        if self.final_softcap:
            logits = self.final_softcap * torch.tanh(logits / self.final_softcap)
        return logits

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        chunk: int = DEFAULT_CHUNK,
        ignore_index: int = IGNORE_INDEX,
        position_ids: Optional[torch.Tensor] = None,
        seg_ids: Optional[torch.Tensor] = None,
        mm: Optional[dict] = None,
    ) -> torch.Tensor:
        """Shifted causal-LM cross-entropy.

        Frozen head: the streaming fused head (never materializes ``[tokens,
        vocab]``), which also applies any final-logit softcap (Gemma2) in-tile.
        Trainable head (``train_head``/``lora_head``): standard autograd so the
        head weight gets a gradient -- but logits are computed only at the
        *supervised* positions (labels != ignore_index), so memory scales with
        the number of supervised tokens, not the full sequence.

        ``position_ids`` / ``seg_ids`` enable sample packing (per-document position
        resets + block-diagonal attention). The shifted CE needs no packing special
        case: at a document boundary the shift predicts the next document's first
        token, which is always a masked (-100) prompt token, so it contributes no
        loss. ``mm`` is the image splice (see :meth:`forward`).

        With an MTP head attached the head's next-token loss (its state at
        ``i`` vs label ``i+1`` -- the same shifted CE through the same LM head)
        is added: ``trunk + mtp_loss_weight * mtp`` while the trunk trains,
        the head's loss ALONE when it doesn't (``trunk_trainable()`` False --
        the trunk's loss is then a constant, and skipping it saves a head
        pass). The components land in ``last_losses`` for logging."""
        if self.mtp is None:
            hidden = self.forward(input_ids, attention_mask, position_ids, seg_ids, mm=mm)
            return self._head_loss(hidden, labels, chunk, ignore_index)
        hidden, mtp_hidden = self.forward(input_ids, attention_mask, position_ids,
                                          seg_ids, mm=mm, mtp=True)
        mtp_loss = self._head_loss(mtp_hidden, labels, chunk, ignore_index)
        if not self.trunk_trainable():
            self.last_losses = {"mtp": float(mtp_loss.detach())}
            return mtp_loss
        trunk_loss = self._head_loss(hidden, labels, chunk, ignore_index)
        self.last_losses = {"trunk": float(trunk_loss.detach()),
                            "mtp": float(mtp_loss.detach())}
        return trunk_loss + self.mtp_loss_weight * mtp_loss.to(trunk_loss.device)

    def _head_loss(self, hidden: torch.Tensor, labels: torch.Tensor,
                   chunk: int = DEFAULT_CHUNK,
                   ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
        """Shifted CE of a final-norm state ``[b, t, d]`` through the LM head
        (frozen fused / chunked heads, or the trainable/LoRA head) -- the
        trunk's state or the MTP head's, which share the head."""
        # Materialize logits only at supervised positions when the head trains
        # (train_head OR lora_head) -- the fused heads are frozen-head only (no
        # weight/LoRA gradient). Memory scales with the supervised token count.
        # A frozen softcapped head (Gemma) stays on the fused paths below, which
        # apply the tanh cap in-tile. Under adapters_disabled() the trainable/
        # LoRA head is part of the adapter, so the frozen fused path is used.
        htr = getattr(self, "head_token_rows", None)
        if (self.train_head or self.lora_head or htr is not None) and not self._adapters_off:
            d = hidden.shape[-1]
            hs = hidden[:, :-1, :].reshape(-1, d)                 # shift
            lbl = labels[:, 1:].reshape(-1).to(hs.device)
            valid = lbl != ignore_index

            # train_head -> the trainable full head (or shared tied embed_weight.t());
            # otherwise the frozen head weight (a lora_head delta is added below).
            w = self._effective_head_weight()                     # [d, V]
            # The frozen base loads under inference_mode, so its head weight is an
            # inference tensor. hs requires grad, so `hs @ w` would save w for backward
            # -- forbidden for inference tensors. Clone to a normal tensor when the head
            # is frozen (train_head already owns a normal Parameter). Negligible: a
            # [d, V] clone once per step. Same fix as the Liger RMSNorm weight (#106).
            if torch.is_inference(w):
                w = w.clone()
            if not bool(valid.any()):
                # No supervised tokens: keep the graph alive with a 0 grad for every
                # trainable surface touched here (full head and/or head-LoRA a/b).
                z = hs.sum() * 0.0
                if self.train_head:
                    z = z + w.sum() * 0.0
                if self.lora_head:
                    z = z + self.head_lora_a.sum() * 0.0 + self.head_lora_b.sum() * 0.0
                if htr is not None:
                    z = z + (htr.sum() * 0.0).to(z.device)
                return z

            hs_valid = backbone.to_device(hs[valid], w.device)
            tgt_valid = lbl[valid].to(w.device)
            ha = self.head_lora_a.to(w.device) if self.lora_head else None
            hb = self.head_lora_b.to(w.device) if self.lora_head else None
            htr_dev = htr.to(w.device) if htr is not None else None
            tids_dev = self.token_ids.to(w.device) if htr is not None else None
            # Token-chunked fp32-softmax CE (M21): avoids materializing [M, V]
            # AND prevents fp16 logit-gradient subnormal underflow on EXL3
            # heads when lora_head / head_token_rows / train_head is active.
            return trainable_head_cross_entropy(
                hs_valid,
                tgt_valid,
                w,
                train_head=bool(self.train_head),
                head_lora_a=ha,
                head_lora_b=hb,
                lora_scale=self._module_lora_scale if self.lora_head else 1.0,
                head_token_rows=htr_dev,
                token_ids=tids_dev,
                chunk=chunk,
                softcap=self.final_softcap,
                vocab_limit=self.logical_vocab_size() or 0,
            )
        # The fused head matmuls hidden against the frozen head weight, which
        # lives on the head's device; co-locate them (no-op single-device).
        hidden = backbone.to_device(hidden, self._head_device)
        labels = labels.to(hidden.device)
        v_lim = self.logical_vocab_size() or 0
        # Chunked-vocab head: reconstruct + matmul the head in vocab tiles so the
        # full [hidden, vocab] weight is never built at once (frees the output card
        # for big vocabs). Falls through to the single-shot fused head when off or
        # when the head can't slice.
        if self.head_vocab_chunk > 0 and self._head_slice is not None:
            slice_fn, vocab_size, granularity = self._head_slice
            return fused_linear_cross_entropy_vocab_chunked(
                hidden, slice_fn, labels, vocab_size,
                vocab_chunk=self.head_vocab_chunk, token_chunk=chunk,
                ignore_index=ignore_index, granularity=granularity, shift=True,
                softcap=self.final_softcap, vocab_limit=v_lim,
            )
        return fused_linear_cross_entropy(
            hidden, self.lm_head_weight_fn(), labels,
            chunk=chunk, ignore_index=ignore_index, shift=True,
            softcap=self.final_softcap, vocab_limit=v_lim,
        )

    # --- EBFT feature taps ---------------------------------------------------

    def feature_block_indices(self, fracs=(0.25, 0.50, 0.75)) -> list[int]:
        """0-based block execution indices for EBFT feature extraction at
        fractional depths. Uses ``len(self.layer_plan)`` for looped decoders
        (Inkling2, R2-28) and ``len(self.blocks)`` otherwise."""
        plan = getattr(self, "layer_plan", None)
        L = len(plan) if plan is not None else len(self.blocks)
        idxs = sorted({max(1, min(L, math.floor(L * f))) - 1 for f in fracs})
        return idxs

    @contextlib.contextmanager
    def collect_hidden(self, block_indices, positions=None):
        """Collect the residual stream after selected blocks during forwards
        inside this context (the EBFT feature-network taps).

        ``block_indices``: 0-based indices into ``self.blocks``; index ``i``
        stores the residual stream AFTER block ``i`` (HF's
        ``output_hidden_states[i+1]``, pre final-norm). ``positions``: optional
        ``[b, P]`` long tensor of token positions to gather per row, keeping
        the stored tensors at ``[b, P, d]`` instead of the full ``[b, t, d]``
        stream (the full stream at fp32 is hundreds of MB per tap on real
        batches -- always pass positions in training loops).

        Collected tensors are detached fp32, left on their block's device, in
        ``self.collected`` (dict block index -> tensor), overwritten by each
        forward inside the context. Not reentrant (one active spec at a time),
        and composes with ``adapters_disabled()`` for the frozen feature
        network phi."""
        assert self._collect_spec is None, "collect_hidden is not reentrant"
        self._collect_spec = (set(int(i) for i in block_indices), positions)
        self.collected: dict[int, torch.Tensor] = {}
        try:
            yield self
        finally:
            self._collect_spec = None

    # --- preference training (DPO / KTO) ------------------------------------

    @contextlib.contextmanager
    def adapters_disabled(self):
        """Run the forward as the PURE frozen base model (the reference model
        for DPO/KTO), the PEFT disable-adapter trick -- no second model copy:

          * every per-linear LoRA term is skipped AND any pissa offset with it
            (they cancel at init, so dropping both is exactly the base ``W_q``);
          * the trainable / LoRA embedding and LM head are ignored.

        For ``init_lora`` default/eva/pissa the reference equals the step-0
        policy exactly. For ``qerr`` the step-0 policy is the error-repaired
        model while the reference is the raw quantized base, so rewards start
        slightly nonzero -- the trainer prints a note.

        Restores the previous state on exit (exception-safe); reentrant."""
        prev_net = self._adapters_off
        prev = [w.adapter_enabled for w in self._wrappers]
        self._adapters_off = True
        for w in self._wrappers:
            w.adapter_enabled = False
        try:
            yield self
        finally:
            self._adapters_off = prev_net
            for w, p in zip(self._wrappers, prev):
                w.adapter_enabled = p

    def compute_logps(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        chunk: int = DEFAULT_CHUNK,
        ignore_index: int = IGNORE_INDEX,
        position_ids: Optional[torch.Tensor] = None,
        mm: Optional[dict] = None,
        return_per_token: bool = False,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sequence summed completion log-probabilities (DPO / KTO).

        Returns ``(logps, counts)``: ``logps[b]`` = sum over the supervised
        (shifted-label != ignore_index) positions of ``log p(label | prefix)``,
        fp32, differentiable; ``counts[b]`` = the number of supervised tokens
        (for length-normalized variants like IPO). Streams through the fused
        heads with ``reduction="none"``, so the ``[tokens, vocab]`` logits are
        never materialized -- same memory story as :meth:`compute_loss`.

        ``return_per_token=True`` returns ``(token_logps, mask)`` instead:
        ``token_logps[b, t-1]`` = ``log p(label | prefix)`` at every
        supervised shifted position (fp32, differentiable; an exact 0
        elsewhere) and ``mask[b, t-1]`` = bool of the supervised positions.
        One forward then serves several maskings (ORPO's full-sequence NLL
        next to its completion-only odds) and per-token objectives (GRPO's
        ratios and KL).

        ``temperature`` (> 0, default 1.0) scales logits as ``logits / temperature``
        before softmax so on-policy RL gradients (EBFT / GRPO) match the rollout
        sampling temperature (R2-11).

        Matches TRL's convention (sum over completion tokens, prompt masked).
        One sequence per batch ROW: sample packing is not supported here (a
        packed block would sum across its documents), so no ``seg_ids``.
        The trainable/LoRA head paths are not wired (preference training runs
        frozen-head); use plain LoRA targets.
        """
        assert not ((self.train_head or self.lora_head)
                    and not self._adapters_off), \
            "compute_logps supports the frozen LM head only (no --train-head/--lora-head)"
        hidden = self.forward(input_ids, attention_mask, position_ids, mm=mm)
        hidden = backbone.to_device(hidden, self._head_device)
        labels = labels.to(hidden.device)
        v_lim = self.logical_vocab_size() or 0
        if self.head_vocab_chunk > 0 and self._head_slice is not None:
            slice_fn, vocab_size, granularity = self._head_slice
            nll = fused_linear_cross_entropy_vocab_chunked(
                hidden, slice_fn, labels, vocab_size,
                vocab_chunk=self.head_vocab_chunk, token_chunk=chunk,
                ignore_index=ignore_index, granularity=granularity, shift=True,
                softcap=self.final_softcap, reduction="none",
                temperature=temperature, vocab_limit=v_lim,
            )
        else:
            nll = fused_linear_cross_entropy(
                hidden, self.lm_head_weight_fn(), labels,
                chunk=chunk, ignore_index=ignore_index, shift=True,
                softcap=self.final_softcap, reduction="none",
                temperature=temperature, vocab_limit=v_lim,
            )
        b, t = labels.shape
        # Ignored positions carry an exact 0 in the per-token NLL, so the row
        # sum is the completion logprob with the prompt contributing nothing.
        token_logps = -nll.view(b, t - 1).float()
        mask = labels[:, 1:] != ignore_index
        if return_per_token:
            return token_logps, mask
        return token_logps.sum(dim=-1), mask.sum(dim=-1)

    # --- adapter parameters / IO ------------------------------------------

    @torch.no_grad()
    def apply_init_lora(self, mode: str, ref_model_dir: Optional[str] = None,
                        svd_niter: int = 16, verbose: bool = True,
                        eva_batches=None) -> None:
        """
        Replace the default (kaiming/zeros) adapter init with an SVD-based one:
        ``"pissa"`` (principal components of the frozen base, trained against a
        frozen-offset residual), ``"qerr"`` (top-r of the quantization error
        vs the original model at ``ref_model_dir``) or ``"eva"`` (top-r
        right-singular vectors of each target's input activations, streamed
        from ``eva_batches`` -- an iterable of :meth:`forward` kwargs dicts of
        real training data). See ``training.lora_init``.
        Call after construction and BEFORE ``load_adapter`` -- a resume restores
        the exact saved tensors (including pissa offsets) over this.
        """
        from .lora_init import apply_init_lora as _apply
        _apply(self, mode, ref_model_dir=ref_model_dir,
               svd_niter=svd_niter, verbose=verbose, eva_batches=eva_batches)

    def set_quant_aware(self, mode: str, scale: float = 1.0,
                        ref_model_dir: Optional[str] = None, seed: int = 0,
                        verbose: bool = True) -> None:
        """
        Enable a quantization-aware training mode on the adapted linears:
        ``"noise"`` (fresh per-micro-batch pseudo-quantization noise on the
        frozen weight) or ``"ste"`` (the effective adapter delta snapped to a
        quant-floor grid with a straight-through gradient); ``"none"``
        disables. σ per layer is measured against ``ref_model_dir`` (the
        original unquantized HF dir) when given, else estimated from the
        trellis bitrate. Run configuration, not learned state -- call after
        construction / resume each run (nothing is persisted). See
        ``training.quant_aware`` for the design and determinism contract.
        """
        _qa.configure_quant_aware(self, mode, scale=scale,
                                  ref_model_dir=ref_model_dir, seed=seed,
                                  verbose=verbose)
        self.quant_aware = mode if mode not in (None, "") else "none"
        self.quant_aware_scale = float(scale)

    # Every accessor below returns only params that still TRAIN: freeze_trunk
    # (MTP stage 2) turns requires_grad off on the trunk side while the
    # wrappers keep their (resumed) values, and the optimizer / grad clip /
    # trainable count must not see those. Without freeze_trunk nothing is
    # filtered (every adapter param is created with requires_grad=True).
    def lora_parameters(self) -> list[nn.Parameter]:
        ps: list[nn.Parameter] = []
        for w in self._wrappers:
            if w.r > 0:
                ps += [w.lora_a, w.lora_b]
        # Embed/head LoRA adapters are small and GPU-resident (never offloaded), so
        # they ride with the per-linear LoRA: optimized by the main optimizer and
        # included in the grad clip. Trained token rows likewise.
        ps += self.module_lora_parameters()
        ps += self.trainable_token_parameters()
        ps += self.ple_parameters()
        ps += self.ngram_row_parameters()
        return [p for p in ps if p.requires_grad]

    def trainable_token_parameters(self) -> list[nn.Parameter]:
        """The trained embedding rows (``trainable_tokens``) and, when the head
        columns train separately, those too. A tied head shares the embedding
        rows (one Parameter), listed once. Read via getattr so a headless
        instance returns []."""
        ps: list[nn.Parameter] = []
        tr = getattr(self, "token_rows", None)
        if tr is not None:
            ps.append(tr)
        htr = getattr(self, "head_token_rows", None)
        if htr is not None and htr is not tr:
            ps.append(htr)
        return [p for p in ps if p.requires_grad]


    def module_lora_parameters(self) -> list[nn.Parameter]:
        """LoRA adapters on the embedding / LM head (lora_embed / lora_head), if any.
        Read via getattr so a headless instance (no __init__) returns []."""
        ps: list[nn.Parameter] = []
        if getattr(self, "embed_lora_a", None) is not None:
            ps += [self.embed_lora_a, self.embed_lora_b]
        if getattr(self, "head_lora_a", None) is not None:
            ps += [self.head_lora_a, self.head_lora_b]
        return [p for p in ps if p.requires_grad]

    def modules_to_save_parameters(self) -> list[nn.Parameter]:
        """Trainable full embed/head params (PEFT ``modules_to_save``), if any.
        For a tied model this is the single shared embedding weight."""
        ps: list[nn.Parameter] = []
        if self.embed_weight is not None:
            ps.append(self.embed_weight)
        if self.head_weight is not None:
            ps.append(self.head_weight)
        return [p for p in ps if p.requires_grad]

    def mtp_parameters(self) -> list[nn.Parameter]:
        """The MTP head's adapter params (empty without a head)."""
        ps: list[nn.Parameter] = []
        for w in getattr(self, "_mtp_wrappers", []):
            if w.r > 0:
                ps += [w.lora_a, w.lora_b]
        return ps

    def trainable_parameters(self) -> list[nn.Parameter]:
        """All trainable params: LoRA adapters + any full-trained embed/head."""
        return self.lora_parameters() + self.modules_to_save_parameters()

    def lora_param_groups(self, weight_decay: float, base_lr: float | None = None,
                          module_lora_lr_mul: float = 1.0,
                          lr_groups: Optional[list[dict]] = None,
                          trainable_tokens_lr: float | None = None,
                          ple_lr: float | None = None,
                          ngram_rows_lr: float | None = None) -> list[dict]:
        """LoRA-only param groups. With ``module_lora_lr_mul != 1`` the embed/head
        LoRA adapters get their OWN group at ``base_lr * module_lora_lr_mul``
        (S64: at the shared LR the head LoRA lands ~8x short of its optimum on
        its own descent direction). The per-linear group stays group 0, whose LR
        the log line and the offload-optimizer mirror read.

        ``lr_groups`` (axolotl's ``lr_groups``): per-linear adapters whose
        module matches a group spec leave group 0 for that group's own LR --
        see :func:`resolve_lr_groups` for the spec format (``modules``
        substrings / ``re:`` regexes, ``layers`` indices, the
        ``global_attention`` / ``sliding_attention`` keywords). Those groups
        follow group 0 in spec order, each carrying its ``name``. Trained token
        rows (``trainable_tokens``) get a weight-decay-free group of their own
        (at ``trainable_tokens_lr`` when given, else the base LR), last."""
        per_linear: list[nn.Parameter] = []
        for w in self._wrappers:
            if w.r > 0 and w.lora_a.requires_grad:
                per_linear += [w.lora_a, w.lora_b]
        extra: list[dict] = []
        if lr_groups:
            assert base_lr is not None, "lr_groups need base_lr"
            per_linear, extra = resolve_lr_groups(
                [w for w in self._wrappers if w.r > 0 and w.lora_a.requires_grad],
                getattr(self, "_block_meta", None), lr_groups, base_lr, weight_decay)
        mod = self.module_lora_parameters()
        if not mod or module_lora_lr_mul == 1.0:
            groups = [{"params": per_linear + mod, "weight_decay": weight_decay}]
        else:
            assert base_lr is not None, "module_lora_lr_mul != 1 needs base_lr"
            groups = [{"params": per_linear, "weight_decay": weight_decay},
                      {"params": mod, "weight_decay": weight_decay,
                       "lr": base_lr * module_lora_lr_mul}]
        groups += extra
        tok = self.trainable_token_parameters()
        if tok:
            g = {"params": tok, "weight_decay": 0.0, "name": "trainable_tokens"}
            if trainable_tokens_lr is not None:
                g["lr"] = float(trainable_tokens_lr)
            groups.append(g)
        # The fully-trained PLE tensors (train_ple) and the n-gram row deltas
        # (train_ngram_rows): their own groups, no weight decay (the norms are
        # (1 + w) offsets and the rows are deltas on a frozen base -- decay
        # would pull both toward "no change", not toward a prior).
        ple = self.ple_parameters()
        if ple:
            g = {"params": ple, "weight_decay": 0.0, "name": "ple"}
            if ple_lr is not None:
                g["lr"] = float(ple_lr)
            groups.append(g)
        ngr = self.ngram_row_parameters()
        if ngr:
            g = {"params": ngr, "weight_decay": 0.0, "name": "ngram_rows"}
            if ngram_rows_lr is not None:
                g["lr"] = float(ngram_rows_lr)
            groups.append(g)
        return groups

    def param_groups(self, weight_decay: float, base_lr: float | None = None,
                     module_lora_lr_mul: float = 1.0,
                     lr_groups: Optional[list[dict]] = None,
                     trainable_tokens_lr: float | None = None,
                     ple_lr: float | None = None,
                     ngram_rows_lr: float | None = None) -> list[dict]:
        """Optimizer param groups: weight decay on the LoRA params, but NONE on
        the full embed/head (weight-decaying a whole embedding table is harmful)."""
        groups = self.lora_param_groups(weight_decay, base_lr, module_lora_lr_mul,
                                        lr_groups, trainable_tokens_lr, ple_lr,
                                        ngram_rows_lr)
        ms = self.modules_to_save_parameters()
        if ms:
            groups.append({"params": ms, "weight_decay": 0.0, "name": "modules_to_save"})
        return groups

    @torch.no_grad()
    def trainable_token_stats(self) -> list[dict]:
        """Per trained token: cosine to its init row, relative move
        ``|row - init| / |init|`` and ``|row| / |init|`` -- the three numbers
        to watch on a new-vocabulary stage (an untouched row reads 1 / 0 / 1;
        a row that has drifted far from a description init may be forgetting
        it). Empty without trainable tokens."""
        tr = getattr(self, "token_rows", None)
        if tr is None:
            return []
        cur = tr.detach().float().cpu()
        init = self._token_init_rows.float()
        cos = F.cosine_similarity(cur, init, dim=-1)
        move = (cur - init).norm(dim=-1) / init.norm(dim=-1).clamp_min(1e-12)
        nrm = cur.norm(dim=-1) / init.norm(dim=-1).clamp_min(1e-12)
        return [{"token_id": int(t), "cos_to_init": float(c), "rel_move": float(m),
                 "norm_ratio": float(n)}
                for t, c, m, n in zip(self.token_ids.tolist(), cos, move, nrm)]


    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def named_trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Deterministic ``(canonical_name, param)`` list for every currently
        trainable parameter, used as the optimizer parameter-name manifest on
        checkpoint save/resume (R2-18/R3-26) and for optional FP32 master
        weight persistence (R2-24/R3-24)."""
        out: list[tuple[str, nn.Parameter]] = []
        for w in self._wrappers:
            if w.r > 0 and w.lora_a.requires_grad:
                out.append((f"{w.key}.lora_a", w.lora_a))
                out.append((f"{w.key}.lora_b", w.lora_b))
        if self.embed_lora_a is not None and self.embed_lora_a.requires_grad:
            out.append(("embed_tokens.lora_a", self.embed_lora_a))
            out.append(("embed_tokens.lora_b", self.embed_lora_b))
        if self.head_lora_a is not None and self.head_lora_a.requires_grad:
            out.append(("lm_head.lora_a", self.head_lora_a))
            out.append(("lm_head.lora_b", self.head_lora_b))
        tr = getattr(self, "token_rows", None)
        if tr is not None and tr.requires_grad:
            out.append(("trainable_tokens.embed", tr))
            if self.trainable_tokens_head == "separate" and getattr(self, "head_token_rows", None) is not None:
                if self.head_token_rows.requires_grad:
                    out.append(("trainable_tokens.head", self.head_token_rows))
        for name, prm in self.ple_named_parameters():
            if prm.requires_grad:
                out.append((f"ple.{name}", prm))
        ngr = getattr(self, "ngram_rows", None)
        if ngr is not None and ngr.requires_grad:
            out.append(("ngram_rows.delta", ngr))
        if self.embed_weight is not None and self.embed_weight.requires_grad:
            out.append(("modules_to_save.embed_tokens", self.embed_weight))
        if self.head_weight is not None and self.head_weight.requires_grad:
            out.append(("modules_to_save.lm_head", self.head_weight))
        return out

    def param_name_map(self) -> dict[int, str]:
        """Map ``id(param) -> canonical_name`` for all currently trainable params."""
        return {id(p): name for name, p in self.named_trainable_parameters()}

    @torch.no_grad()
    def zero_optimizer_padding_(self, opt) -> int:
        """Scrub restored optimizer moment tensors on EXL3-padded LoRA slices
        (R2-23) so stale padding moments from older checkpoints cannot push
        non-zero weights into the padding region on the next step."""
        scrubbed = 0
        pairs = []
        for w in self._wrappers:
            if w.r > 0 and (w.in_real < w.lora_a.shape[0] or w.out_real < w.lora_b.shape[1]):
                pairs.append((w.lora_a, w.lora_b, w.in_real, w.out_real))
        if getattr(self, "head_lora_a", None) is not None and hasattr(self, "_head_lora_real"):
            in_r, out_r = self._head_lora_real
            if in_r < self.head_lora_a.shape[0] or out_r < self.head_lora_b.shape[1]:
                pairs.append((self.head_lora_a, self.head_lora_b, in_r, out_r))
        for a, b, in_r, out_r in pairs:
            if in_r < a.shape[0] and a in opt.state:
                for v in opt.state[a].values():
                    if isinstance(v, torch.Tensor) and v.shape == a.shape:
                        v[in_r:].zero_()
                        scrubbed += 1
            if out_r < b.shape[1] and b in opt.state:
                for v in opt.state[b].values():
                    if isinstance(v, torch.Tensor) and v.shape == b.shape:
                        v[:, out_r:].zero_()
                        scrubbed += 1
        return scrubbed

    @torch.no_grad()
    def apply_to_native(self, scaling: float = 1.0) -> None:
        """
        Push the *current* adapter weights into the underlying native ``Linear``
        modules' runtime LoRA slots, so that ``model.forward`` / generation
        reflects the adapter. Independent of the training forward (which reads
        only the frozen base weight), so this is safe to call mid-training to
        sample progress. Call :meth:`remove_from_native` to revert to base.

        The native ``Linear.apply_lora`` computes ``x @ A @ B`` with no extra
        scale, so the LoRA scale is folded into B here.

        MoE caveat: runtime LoRA fires only through ``Linear.forward``, and the
        quantized ``BlockSparseMLP`` inference forward dispatches its routed
        experts through fused kernels (bc / mgemm / exl3_moe) that bypass it --
        so ROUTED-expert adapters will NOT be reflected in native generation
        (live samples / qlora_infer_native). They still train correctly; deploy
        them by merge-and-requantize (the recommended path per the handoff's
        finding C anyway). A one-time warning is printed when that applies.
        """
        if not getattr(self, "_warned_moe_apply", False) and any(
                w.r > 0 and ".experts." in w.key for w in self._wrappers):
            self._warned_moe_apply = True
            print(" -- warning: routed-expert LoRA adapters are installed in the "
                  "runtime slots, but the fused MoE inference kernels bypass "
                  "them: native generation will NOT reflect the expert "
                  "adapters. Merge-and-requantize to deploy them.")
        for w in self._wrappers:
            if w.r <= 0:
                continue
            a = w.lora_a.detach()
            b = w.lora_b.detach() * (w.scale * scaling)
            if w.init_a0 is not None:
                # PiSSA: the effective delta is s·(AB - A0B0); the runtime slot
                # gets the rank-2r concatenation so generation matches training.
                # Concatenate from the exact fp32 masters, not the compute-dtype
                # device copies: A ≈ A0 early in training, and a bf16-rounded A0
                # against an fp32 A leaves a spurious residual comparable to the
                # trained delta itself.
                a = torch.cat([a, w.init_a0_master.to(a.device)], dim=1)
                b = torch.cat([b, w.init_b0_master.to(b.device)
                               * (-w.scale * scaling)], dim=0)
            # The runtime slots keep A in PEFT's [r, in] orientation; the
            # trainer's master is [in, r].
            backbone.set_runtime_lora(w.linear, self, a.t().contiguous().to(torch.float16),
                                      b.to(torch.float16))
        self._apply_token_rows_to_native(scaling)
        self._apply_ple_to_native(scaling)
        if getattr(self, "head_lora_a", None) is not None and getattr(self, "lm_head", None) is not None:
            ha = self.head_lora_a.detach()
            hb = self.head_lora_b.detach() * (self._module_lora_scale * scaling)
            backbone.set_runtime_lora(
                self.lm_head, self,
                ha.t().contiguous().to(torch.float16),
                hb.to(torch.float16),
            )

    _native_ple_backup = None       # {tensor name: original live tensor copy}

    @torch.no_grad()
    def _apply_ple_to_native(self, scaling: float) -> None:
        """Write the fully-trained PLE tensors into the inference module (in
        place, originals kept for remove_from_native) and install the trained
        n-gram row deltas in its table, so native generation reads them."""
        ple_mods = getattr(self, "_ple_modules", {})
        if not ple_mods:
            return
        if self.ple_named_parameters() and self._native_ple_backup is None:
            backup = {}
            trained = dict(self.ple_named_parameters())
            for bi, mod in ple_mods.items():
                for name, live in backbone.ple_trained_tensors(mod).items():
                    prm = trained.get(name)
                    if prm is None:
                        continue
                    backup[name] = live.clone()
                    w0 = self._ple_init[name].to(live.device, torch.float32).view_as(live)
                    new = w0 + scaling * (prm.detach().to(live.device, torch.float32).view_as(live) - w0)
                    live.copy_(new.to(live.dtype))
            self._native_ple_backup = backup
        rows = getattr(self, "ngram_rows", None)
        if rows is not None:
            (bi, mod), = ple_mods.items()
            backbone.ple_ngram_table(mod).set_row_delta(self.ngram_uids, rows.detach(), scaling)

    # Backup of the native embedding's original rows while the trained rows
    # are swapped in (apply_to_native); None when not applied.
    _native_token_rows_backup = None

    @torch.no_grad()
    def _apply_token_rows_to_native(self, scaling: float = 1.0) -> None:
        """Push the trained token rows into the native model so generation
        reflects them: the embedding rows are overwritten in place (backed up
        for :meth:`remove_from_native`), and trained head columns ride the
        head Linear's runtime LoRA slot as a rank-n adapter -- A = the column
        deltas ``[n, d]``, B = a one-hot column selector ``[n, V]`` -- so no
        full head copy is needed. ``scaling`` interpolates the delta from the
        base (0) to the trained rows (1)."""
        tr = getattr(self, "token_rows", None)
        if tr is None:
            return
        table = getattr(self.embed, "embedding", None)
        w = getattr(table, "weight", None)
        if w is None:
            if not getattr(self, "_warned_token_rows_apply", False):
                self._warned_token_rows_apply = True
                print(" -- warning: the native embedding is a streamed/quantized table; "
                      "live samples will NOT reflect the trained token rows.")
            return
        ids = self.token_ids.to(w.device)
        if self._native_token_rows_backup is None:
            self._native_token_rows_backup = w.data[ids].clone()
        base = self._native_token_rows_backup.to(torch.float32)
        new = base + scaling * (tr.detach().to(base.device).to(torch.float32) - base)
        w.data[ids] = new.to(w.dtype)
        htr = getattr(self, "head_token_rows", None)
        if htr is not None and self.trainable_tokens_head != "off":
            hw = backbone.head_weight_closure(self.lm_head)()                  # [d, V]
            hid, vocab = hw.shape
            hids = self.token_ids.to(hw.device)
            base_cols = hw[:, hids].t().to(torch.float32)                      # [n, d]
            delta = scaling * (htr.detach().to(base_cols.device).to(torch.float32) - base_cols)
            sel = torch.zeros(len(self.token_ids), vocab, dtype=torch.float16, device=hw.device)
            sel[torch.arange(len(self.token_ids), device=hw.device), hids] = 1.0
            backbone.set_runtime_lora(self.lm_head, self, delta.to(torch.float16).contiguous(), sel)

    @torch.no_grad()
    def remove_from_native(self) -> None:
        """Remove this adapter from the native modules' runtime LoRA slots."""
        for w in self._wrappers:
            if w.r <= 0:
                continue
            backbone.clear_runtime_lora(w.linear, self)
        if getattr(self, "head_lora_a", None) is not None and getattr(self, "lm_head", None) is not None:
            backbone.clear_runtime_lora(self.lm_head, self)
        if self._native_token_rows_backup is not None:
            w = self.embed.embedding.weight
            w.data[self.token_ids.to(w.device)] = self._native_token_rows_backup.to(w.dtype)
            self._native_token_rows_backup = None
            if getattr(self, "head_token_rows", None) is not None:
                backbone.clear_runtime_lora(self.lm_head, self)
        ple_mods = getattr(self, "_ple_modules", {})
        if self._native_ple_backup is not None:
            for bi, mod in ple_mods.items():
                for name, live in backbone.ple_trained_tensors(mod).items():
                    if name in self._native_ple_backup:
                        live.copy_(self._native_ple_backup[name])
            self._native_ple_backup = None
        if getattr(self, "ngram_rows", None) is not None:
            for mod in ple_mods.values():
                backbone.ple_ngram_table(mod).clear_row_delta()


    # --- idle offload (serve-only VRAM squeeze) -----------------------------

    # Class default (same pattern as the other non-parameter flags): a net that
    # never offloads -- including headless test instances built via __new__ --
    # is simply "not offloaded".
    _training_state_homes = None

    @torch.no_grad()
    def offload_training_state(self) -> bool:
        """
        Move every tensor that exists only for TRAINING -- the fp32 LoRA /
        embed / head masters (plus their gradients, if any are live) and the
        compute-dtype PiSSA offset copies -- to system memory, remembering each
        tensor's home device so :meth:`restore_training_state` can undo it
        exactly. Value-exact: these are device moves, not casts.

        The inference side is untouched: generation reads the frozen base
        weights and the fp16 runtime LoRA slots installed by
        :meth:`apply_to_native`, which are separate tensors (and
        ``apply_to_native`` / ``save_adapter`` still work while offloaded --
        both normalize devices themselves). The training forward is what
        becomes unavailable until restore.

        Parameter *identity* is preserved (only ``.data`` moves), so optimizer
        ``param_groups`` built from these params stay valid; the caller owns
        moving any optimizer state (see ``RealtimeQLoRA``).

        Returns True if anything actually moved. Idempotent: a second call
        while offloaded is a no-op returning False.
        """
        if self._training_state_homes is not None:
            return False
        homes: list = []
        for p in self.trainable_parameters():
            if p.device.type == "cpu":
                continue
            homes.append(("param", p, p.device))
            p.data = p.data.to("cpu")
            if p.grad is not None:
                p.grad = p.grad.to("cpu")
        for w in self._wrappers:
            for name in ("init_a0", "init_b0"):
                t = getattr(w, name, None)
                if t is not None and t.device.type != "cpu":
                    homes.append(("buffer", (w, name), t.device))
                    setattr(w, name, t.to("cpu"))
        self._training_state_homes = homes
        return bool(homes)

    @torch.no_grad()
    def restore_training_state(self) -> None:
        """Undo :meth:`offload_training_state`: move everything back to its
        recorded home device. No-op if not currently offloaded."""
        homes, self._training_state_homes = self._training_state_homes, None
        if not homes:
            return
        for kind, ref, dev in homes:
            if kind == "param":
                ref.data = ref.data.to(dev)
                if ref.grad is not None:
                    ref.grad = ref.grad.to(dev)
            else:
                w, name = ref
                setattr(w, name, getattr(w, name).to(dev))

    _MANAGED_ADAPTER_FILES = (
        "adapter_model.safetensors",
        "pissa_init.safetensors",
        "modules_to_save.safetensors",
        "lora_modules.safetensors",
        "trainable_tokens.safetensors",
        "ple_modules.safetensors",
        "ngram_rows.safetensors",
        "adapter_config.json",
    )

    _TOKENIZER_COPY_FILES = (
        "tokenizer.json",
        "tokenizer_config.json",
        "added_tokens.json",
        "special_tokens_map.json",
        "tokenizer.model",
    )

    @staticmethod
    def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], dst: str) -> None:
        from safetensors.torch import save_file
        d = os.path.dirname(os.path.abspath(dst))
        fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".safetensors", dir=d)
        os.close(fd)
        try:
            save_file(tensors, tmp)
            os.replace(tmp, dst)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def _atomic_write_json(obj: dict, dst: str) -> None:
        d = os.path.dirname(os.path.abspath(dst))
        fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=d)
        try:
            with os.fdopen(fd, "w", encoding="utf8") as f:
                json.dump(obj, f, indent=2)
            os.replace(tmp, dst)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def save_adapter(self, directory: str,
                     base_model_name_or_path: Optional[str] = None,
                     trainable_token_pieces: Optional[dict[int, str]] = None,
                     tokenizer_dir: Optional[str] = None) -> None:
        """
        Write the trained adapters in PEFT format, keyed by the native module
        path so they load with both PEFT and exllamav3's ``LoRA.from_directory``
        (and hence ``training/qlora_infer_native.py``).

        Internal tensors are ``a=[in, r]`` / ``b=[r, out]``; PEFT stores
        ``lora_A=[r, in]`` / ``lora_B=[out, r]``, so we transpose on save and
        emit the *unscaled* B (the loader reapplies alpha/r).

        Writes every managed file atomically (temp + ``os.replace``) and removes
        obsolete managed sidecars (e.g. stale ``pissa_init.safetensors`` when
        reusing an output dir across PiSSA -> default runs; R2-20/R3-19).
        """
        os.makedirs(directory, exist_ok=True)
        written_files: set[str] = set()

        # PiSSA (init_lora="pissa") trains against a frozen-offset residual base;
        # its true delta is s·(AB - A0B0). Exported adapters must be correct for
        # ANY consumer (PEFT, LoRA.from_directory, merge scripts), so the main
        # adapter_model.safetensors gets the rank-2r standard-LoRA conversion
        # [A | A0] / [s·B ; -s·B0] with alpha'=2r (loader scale 1.0), and the
        # exact fp32 training state (A/B/A0/B0) goes to a pissa_init.safetensors
        # sidecar that load_adapter prefers on resume.
        # Fresh MTP head adapters attached to a PiSSA trunk have no SVD offsets
        # of their own; represent them with zero-product offsets (A0=0, B0=0)
        # so the combined adapter exports and resumes cleanly (R2-22/R3-53).
        mtp_ids = {id(w) for w in getattr(self, "_mtp_wrappers", [])}
        active_wrappers = [w for w in self._wrappers if w.r > 0]
        offsets = [w.init_a0 is not None for w in active_wrappers]
        has_offset = any(offsets)
        if has_offset:
            non_mtp_missing = [w.key for w in active_wrappers
                               if w.init_a0 is None and id(w) not in mtp_ids]
            assert not non_mtp_missing, (
                f"mixed pissa/non-pissa trunk wrappers can't share one adapter "
                f"export (missing offsets on {non_mtp_missing[:4]})")

        state: dict[str, torch.Tensor] = {}
        sidecar: dict[str, torch.Tensor] = {}
        target_leaves: set[str] = set()
        r = alpha = None
        expert_ranks: set[int] = set()   # routed-expert ranks (may differ: expert_r)
        orig_use_rslora = bool(self.use_rslora)
        use_rslora = orig_use_rslora
        for w in self._wrappers:
            if w.r <= 0:
                continue
            w.assert_padding_zero()      # no weight outside the real layer
            if ".experts." in w.key:
                expert_ranks.add(w.r)
            else:
                r, alpha = w.r, w.lora_alpha
            target_leaves.add(w.key.split(".")[-1])
            key = f"base_model.model.{w.key}"
            if has_offset:
                # Convert on CPU from the exact fp32 masters (the on-device
                # offsets are compute-dtype; rounding them against the fp32
                # adapter would corrupt the exported delta).
                a_cpu = w.lora_a.detach().float().cpu()
                b_cpu = w.lora_b.detach().float().cpu()
                a0_m = (w.init_a0_master if w.init_a0_master is not None
                        else torch.zeros_like(a_cpu))
                b0_m = (w.init_b0_master if w.init_b0_master is not None
                        else torch.zeros_like(b_cpu))
                a = torch.cat([a_cpu, a0_m], dim=1)                         # [in, 2r]
                b = torch.cat([b_cpu * w.scale,
                               b0_m * (-w.scale)], dim=0)                   # [2r, out]
                sidecar[f"{w.key}.lora_a"] = a_cpu
                sidecar[f"{w.key}.lora_b"] = b_cpu
                sidecar[f"{w.key}.init_a0"] = a0_m
                sidecar[f"{w.key}.init_b0"] = b0_m
            else:
                a = w.lora_a.detach()
                b = w.lora_b.detach()
            state[f"{key}.lora_A.weight"] = a.t().contiguous().to(torch.float16).cpu()
            state[f"{key}.lora_B.weight"] = b.t().contiguous().to(torch.float16).cpu()

        if r is None:
            # No non-expert per-linear LoRA (e.g. only --lora-embed/--lora-head
            # or only expert_* targets requested); the saved config still needs
            # a rank/alpha -- use the configured ones.
            r, alpha = self.r, self.lora_alpha
        init_lora_r = int(r)
        orig_alpha = float(alpha)
        train_expert_r = None
        # Routed experts trained at a different rank (expert_r): record a PEFT
        # rank_pattern so external consumers scale their B by alpha/expert_r,
        # not alpha/r. (LoRA.from_directory derives each module's rank from the
        # tensor shapes and needs no pattern.)
        rank_pattern = {}
        alpha_pattern = {}
        odd_expert_ranks = expert_ranks - {r}
        if odd_expert_ranks:
            assert len(odd_expert_ranks) == 1, \
                f"mixed routed-expert ranks {sorted(expert_ranks)} can't be " \
                f"described by one rank_pattern"
            er = next(iter(odd_expert_ranks))
            train_expert_r = int(er)
            # Match routed-expert modules on any arch: Qwen keys them under
            # ...mlp.experts.<i>..., Gemma4 under ...layers.<n>.experts.<i>...
            # (no .mlp segment). The \d+ segment keeps Qwen's shared_expert
            # (and any other "expert"-named sibling) out of the pattern.
            pat = r".*\.experts\.\d+\..*"
            rank_pattern = {pat: 2 * er if has_offset else er}
            if has_offset:
                # The pissa conversion folds the scale into B (loader scale must
                # be 1.0), so the pattern-matched modules need alpha == rank too.
                alpha_pattern = {pat: float(2 * er)}
        if has_offset:
            # The exported tensors are rank 2r with the scale folded in.
            r, alpha, use_rslora = 2 * r, float(2 * r), False
        if state:
            self._atomic_save_safetensors(
                state, os.path.join(directory, "adapter_model.safetensors"))
            written_files.add("adapter_model.safetensors")
        if sidecar:
            self._atomic_save_safetensors(
                sidecar, os.path.join(directory, "pissa_init.safetensors"))
            written_files.add("pissa_init.safetensors")

        # Fully-trained embed/head (PEFT modules_to_save). Kept in a SEPARATE file
        # so the LoRA loader (which expects only lora_A/lora_B) is undisturbed;
        # they are large full matrices, applied by merging into the base, not via
        # the runtime LoRA slots. Saved in HF orientation ([vocab, hidden]) under
        # the standard module names.
        modules_to_save: list[str] = []
        ms_state: dict[str, torch.Tensor] = {}
        if self.embed_weight is not None:
            ms_state["model.embed_tokens.weight"] = \
                self.embed_weight.detach().to(torch.float16).cpu()           # [V, d]
            modules_to_save.append("embed_tokens")
        if self.head_weight is not None:
            ms_state["lm_head.weight"] = \
                self.head_weight.detach().t().contiguous().to(torch.float16).cpu()  # [d,V]->[V,d]
            modules_to_save.append("lm_head")
        if ms_state:
            self._atomic_save_safetensors(
                ms_state, os.path.join(directory, "modules_to_save.safetensors"))
            written_files.add("modules_to_save.safetensors")

        # Embed/head LoRA (the low-rank alternative to modules_to_save). Also a
        # SEPARATE file: like modules_to_save, the runtime per-linear LoRA loader
        # doesn't apply these -- they're a merge-path artifact. Internal orientation
        # (embed a:[V,r] b:[r,d]; head a:[d,r] b:[r,V]); rank/alpha come from config.
        module_lora: list[str] = []
        ml_state: dict[str, torch.Tensor] = {}
        if self.embed_lora_a is not None:
            ml_state["embed_tokens.lora_a"] = self.embed_lora_a.detach().to(torch.float16).cpu()
            ml_state["embed_tokens.lora_b"] = self.embed_lora_b.detach().to(torch.float16).cpu()
            module_lora.append("embed_tokens")
        if self.head_lora_a is not None:
            if not lora_padding_is_zero(self.head_lora_a, self.head_lora_b,
                                        *self._head_lora_real):
                raise RuntimeError(
                    "LoRA padding is non-zero on lm_head: the head adapter has "
                    f"weight outside the real {self._head_lora_real} layer -- "
                    "refusing to save")
            ml_state["lm_head.lora_a"] = self.head_lora_a.detach().to(torch.float16).cpu()
            ml_state["lm_head.lora_b"] = self.head_lora_b.detach().to(torch.float16).cpu()
            module_lora.append("lm_head")
        if ml_state:
            self._atomic_save_safetensors(
                ml_state, os.path.join(directory, "lora_modules.safetensors"))
            written_files.add("lora_modules.safetensors")

        # Trained token rows (trainable_tokens): a third SEPARATE file -- the
        # ids and the fp32 rows (exact for resume; tiny: n x hidden), plus the
        # head columns when they train separately. A tied head shares the
        # embedding rows and is marked in the config instead of duplicated.
        tt_state: dict[str, torch.Tensor] = {}
        tr = getattr(self, "token_rows", None)
        if tr is not None:
            tt_state["embed_tokens.token_ids"] = self.token_ids.detach().cpu()
            tt_state["embed_tokens.rows"] = tr.detach().to(torch.float32).cpu()
            if self.trainable_tokens_head == "separate":
                tt_state["lm_head.rows"] = self.head_token_rows.detach().to(torch.float32).cpu()
            self._atomic_save_safetensors(
                tt_state, os.path.join(directory, "trainable_tokens.safetensors"))
            written_files.add("trainable_tokens.safetensors")

        # Engram / PLE layer (Qwen3.8-Flash-Next), two more sidecars: the
        # fully-trained norm / conv tensors under their checkpoint names
        # (ple_modules.safetensors; written into the module by the loader and
        # into the bf16 weights by the merge script), and the n-gram row
        # deltas (ngram_rows.safetensors: the table row ids and the fp32
        # delta per row, only the rows that moved -- a never-touched row's
        # delta is exactly zero; the table itself is never written).
        ple_state: dict[str, torch.Tensor] = {}
        for name, prm in self.ple_named_parameters():
            ple_state[name] = prm.detach().to(torch.float32).cpu()
        if ple_state:
            self._atomic_save_safetensors(
                ple_state, os.path.join(directory, "ple_modules.safetensors"))
            written_files.add("ple_modules.safetensors")
        ng_state: dict[str, torch.Tensor] = {}
        ngr = getattr(self, "ngram_rows", None)
        if ngr is not None:
            d = ngr.detach().to(torch.float32).cpu()
            moved = d.norm(dim=-1) > 0
            ng_state["ngram.uids"] = self.ngram_uids[moved].contiguous()
            ng_state["ngram.delta"] = d[moved].contiguous()
            self._atomic_save_safetensors(
                ng_state, os.path.join(directory, "ngram_rows.safetensors"))
            written_files.add("ngram_rows.safetensors")

        if not (state or ms_state or ml_state or tt_state or ple_state or ng_state):
            raise ValueError("No trainable adapters to save.")

        # R3-35: record expected {id: piece} map for trained token rows (and copy
        # tokenizer files alongside the adapter when available so merge_lora_bf16
        # automatically ships the repurposed tokenizer).
        tt_pieces = trainable_token_pieces
        if tt_pieces is None:
            tt_pieces = getattr(self, "_trainable_token_pieces", None)
        tt_pieces_cfg = ({str(int(k)): str(v) for k, v in tt_pieces.items()}
                         if (tt_state and tt_pieces) else None)
        tok_src = tokenizer_dir or getattr(self, "_tokenizer_dir", None)
        if tt_state and tok_src and os.path.isdir(tok_src):
            for fn in self._TOKENIZER_COPY_FILES:
                src_f = os.path.join(tok_src, fn)
                if os.path.isfile(src_f):
                    shutil.copy2(src_f, os.path.join(directory, fn))

        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": r,
            "lora_alpha": alpha,
            "use_rslora": use_rslora,
            "lora_dropout": getattr(self, "lora_dropout", 0.0),
            "bias": "none",
            "fan_in_fan_out": False,
            "target_modules": sorted(target_leaves),
            **({"rank_pattern": rank_pattern} if rank_pattern else {}),
            **({"alpha_pattern": alpha_pattern} if alpha_pattern else {}),
            "modules_to_save": modules_to_save,
            "lora_embed": self.lora_embed,
            "lora_head": self.lora_head,
            # The embed/head LoRAs in lora_modules.safetensors are saved RAW (no
            # scale folded in) and need alpha/denom applied at load time. That
            # value is NOT recoverable from r/lora_alpha above: a pissa export
            # rewrites those to the converted 2r/2r/rslora=False triple so the
            # per-linear loader computes 1.0, which is wrong for these. Record
            # the module scale explicitly so a loader never has to guess.
            **({"module_lora_scale": self._module_lora_scale} if module_lora else {}),
            "tie_word_embeddings": self.tie_word_embeddings,
            # Trained token rows (trainable_tokens.safetensors): the ids and
            # whether the head columns for them are the same rows (tied), their
            # own tensor (separate) or frozen (off).
            **({"trainable_tokens": self.token_ids.tolist(),
                "trainable_tokens_head": self.trainable_tokens_head,
                # rows are raw table units; the model's input vector is row * scale
                "trainable_tokens_embed_scale": float(backbone.embed_apply(
                    self.embed, torch.ones(1, tr.shape[-1]))[0, 0])} if tt_state else {}),
            **({"trainable_tokens_pieces": tt_pieces_cfg} if tt_pieces_cfg else {}),
            # Engram / PLE sidecars (provenance + what the loader should expect).
            **({"train_ple": sorted(ple_state)} if ple_state else {}),
            **({"ngram_rows": int(ng_state["ngram.uids"].numel()),
                "ngram_rows_total": int(self.ngram_uids.numel()),
                "ngram_table": backbone.ple_ngram_table(
                    next(iter(self._ple_modules.values()))).key} if ng_state else {}),
            "base_model_name_or_path": base_model_name_or_path,

            # Training scale provenance (R2-17/R3-23): exact original r / alpha /
            # use_rslora / expert_r used during training (preserved even under
            # PiSSA where the exported PEFT r/alpha are converted to 2r/2r).
            "init_lora": getattr(self, "init_lora", "default"),
            "init_lora_r": init_lora_r,
            "train_r": init_lora_r,
            "train_alpha": orig_alpha,
            "train_use_rslora": orig_use_rslora,
            **({"train_expert_r": train_expert_r} if train_expert_r is not None else {}),
            # Provenance only (not consumed at load): the quant-aware training
            # mode the adapter was trained under (training.quant_aware).
            "quant_aware": getattr(self, "quant_aware", "none"),
            "quant_aware_scale": getattr(self, "quant_aware_scale", 1.0),
            # MTP head adapters ride in the same adapter_model.safetensors under
            # the head's own module keys (mtp.layers.N..., mtp.fc); a loader
            # given the trunk skips them and one given the head skips the
            # trunk's, so ONE dir serves both models. Provenance only.
            **({"mtp_target_modules": list(self.mtp_target_modules)}
               if getattr(self, "mtp", None) is not None else {}),
        }
        self._atomic_write_json(config, os.path.join(directory, "adapter_config.json"))
        written_files.add("adapter_config.json")

        # Clean up obsolete managed sidecars from prior runs in this dir so stale
        # pissa_init.safetensors / sidecars can never silently revive (R2-20/R3-19).
        for stale in self._MANAGED_ADAPTER_FILES:
            if stale not in written_files:
                sp = os.path.join(directory, stale)
                if os.path.exists(sp):
                    try:
                        os.unlink(sp)
                    except OSError:
                        pass

        extra = f" + modules_to_save {modules_to_save}" if modules_to_save else ""
        extra += f" + module_lora {module_lora}" if module_lora else ""
        extra += (f" + {len(self.token_ids)} trained token rows"
                  f" (head: {self.trainable_tokens_head})") if tt_state else ""
        extra += f" + {len(ple_state)} PLE tensors" if ple_state else ""
        extra += (f" + {int(ng_state['ngram.uids'].numel())}/{int(self.ngram_uids.numel())} "
                  f"n-gram row deltas") if ng_state else ""

        print(f" -- saved native QLoRA adapter ({len(target_leaves)} target types"
              f"{extra}) to {directory}")

    def load_adapter(self, directory: str,
                     allow_scale_mismatch: bool = False) -> int:
        """
        Load adapter weights previously written by :meth:`save_adapter` back into
        the trainable wrappers, to *continue* training from a checkpoint. Inverts
        the save transpose (PEFT ``lora_A=[r, in]`` / ``lora_B=[out, r]`` ->
        internal ``a=[in, r]`` / ``b=[r, out]``).

        Validates that the checkpoint's training ``r``, ``alpha``, ``use_rslora``,
        and ``module_lora_scale`` match the current model (R2-17/R3-23) unless
        ``allow_scale_mismatch=True``. Returns the number of wrappers loaded.
        """
        from safetensors.torch import load_file

        # R2-17 / R3-23: verify training scale hyperparams match the checkpoint
        # before loading weights, so resuming with a different --alpha / --use-rslora
        # cannot silently rescale the existing adapter delta.
        cfg_path = os.path.join(directory, "adapter_config.json")
        saved_cfg = None
        if os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf8") as f:
                saved_cfg = json.load(f)
        no_linear_ckpt = adapter_has_no_linear(directory)
        if saved_cfg is not None and not allow_scale_mismatch:
            has_live_linear = any(w.r > 0 for w in self._wrappers)
            if has_live_linear and not no_linear_ckpt:
                is_pissa_ckpt = (saved_cfg.get("init_lora") == "pissa"
                                 or os.path.exists(os.path.join(directory, "pissa_init.safetensors")))
                # Prefer explicit train_* fields; for legacy non-PiSSA checkpoints
                # fall back to r / lora_alpha / use_rslora (which are the training values).
                s_r = saved_cfg.get("train_r", saved_cfg.get("init_lora_r") if is_pissa_ckpt else saved_cfg.get("r"))
                s_alpha = saved_cfg.get("train_alpha", None if is_pissa_ckpt else saved_cfg.get("lora_alpha"))
                s_rs = saved_cfg.get("train_use_rslora", None if is_pissa_ckpt else saved_cfg.get("use_rslora"))
                live_r = getattr(self, "r", None)
                live_alpha = getattr(self, "lora_alpha", None)
                live_rs = bool(getattr(self, "use_rslora", False))
                diffs = []
                if s_r is not None and live_r is not None and int(s_r) != int(live_r):
                    diffs.append(f"r {s_r} -> {live_r}")
                if s_alpha is not None and live_alpha is not None and abs(float(s_alpha) - float(live_alpha)) > 1e-9:
                    diffs.append(f"alpha {s_alpha} -> {live_alpha}")
                if s_rs is not None and bool(s_rs) != live_rs:
                    diffs.append(f"use_rslora {bool(s_rs)} -> {live_rs}")
                if diffs:
                    raise ValueError(
                        f"resume scale mismatch vs {directory} ({', '.join(diffs)}): "
                        f"changing r/alpha/use_rslora on resume silently rescales the "
                        f"existing adapter delta. Match the checkpoint's LoRA config.")
            if ((self.embed_lora_a is not None or self.head_lora_a is not None)
                    and "module_lora_scale" in saved_cfg):
                s_ms = float(saved_cfg["module_lora_scale"])
                if abs(s_ms - float(self._module_lora_scale)) > 1e-9:
                    raise ValueError(
                        f"resume module_lora_scale mismatch vs {directory}: "
                        f"checkpoint {s_ms} vs current {self._module_lora_scale}")

        # A pissa checkpoint's adapter_model.safetensors holds the CONVERTED
        # rank-2r export (correct for external consumers, wrong shapes for
        # resume); the exact fp32 training state lives in the sidecar. Restore
        # from it when present -- including the frozen offsets, which cannot be
        # recomputed (randomized SVD is not deterministic across runs).
        sidecar_path = os.path.join(directory, "pissa_init.safetensors")
        loaded = 0
        # Energy an OLD checkpoint carried in the EXL3 padding region (trained
        # before the padding was pinned to zero); dropped on load, reported once.
        dropped_pad = 0.0
        # MTP head wrappers may legitimately be absent from the checkpoint:
        # the two-stage recipe resumes a finished TRUNK adapter (freeze_trunk)
        # and fits a fresh head to it. Those start from init (B = 0) with a
        # note; a missing TRUNK tensor is still an error.
        mtp_ids = {id(w) for w in getattr(self, "_mtp_wrappers", [])}
        fresh_mtp = 0
        # A checkpoint that trained NO per-linear adapters (adapter_has_no_linear:
        # stage 1 of the trained-token-rows recipe) resumed into a run WITH
        # targets is that recipe's stage 2: the wrappers keep the init this
        # run just gave them (default, or the pissa offsets computed above)
        # and only the sidecars below are restored. A config that names
        # targets but lacks the tensors is a broken checkpoint and still
        # fails below.
        if no_linear_ckpt:
            n_fresh = sum(1 for w in self._wrappers if w.r > 0)
            if n_fresh:
                print(f" -- note: {directory} carries no per-linear adapters; {n_fresh} "
                      f"wrappers keep their fresh "
                      f"{getattr(self, 'init_lora', 'default')} init")
        elif os.path.exists(sidecar_path):
            sc = load_file(sidecar_path)
            with torch.no_grad():
                for w in self._wrappers:
                    if w.r <= 0:
                        continue
                    if id(w) in mtp_ids and f"{w.key}.lora_a" not in sc:
                        # R2-22 / R3-53: fresh MTP wrapper on a PiSSA trunk gets
                        # zero-product offsets so subsequent saves succeed cleanly.
                        if w.init_a0 is None:
                            w.set_init_offset(
                                torch.zeros_like(w.lora_a, dtype=torch.float32, device="cpu"),
                                torch.zeros_like(w.lora_b, dtype=torch.float32, device="cpu"),
                            )
                        fresh_mtp += 1
                        continue
                    try:
                        a = sc[f"{w.key}.lora_a"]
                        b = sc[f"{w.key}.lora_b"]
                        a0 = sc[f"{w.key}.init_a0"]
                        b0 = sc[f"{w.key}.init_b0"]
                    except KeyError as e:
                        raise KeyError(f"pissa checkpoint missing tensors for "
                                       f"{w.key}") from e
                    if a.shape != w.lora_a.shape or b.shape != w.lora_b.shape:
                        raise ValueError(
                            f"pissa adapter shape mismatch for {w.key}: "
                            f"checkpoint a{tuple(a.shape)}/b{tuple(b.shape)} vs "
                            f"model a{tuple(w.lora_a.shape)}/"
                            f"b{tuple(w.lora_b.shape)} -- do --r/--targets "
                            f"match the checkpoint?")
                    w.lora_a.copy_(a.to(w.lora_a.dtype).to(w.lora_a.device))
                    w.lora_b.copy_(b.to(w.lora_b.dtype).to(w.lora_b.device))
                    dropped_pad += w.zero_padding_()
                    dropped_pad += w.set_init_offset(a0, b0)
                    loaded += 1
            self.init_lora = "pissa"
            print(f" -- resumed {loaded} pissa adapters (+frozen offsets) from "
                  f"{directory}")
        elif getattr(self, "init_lora", "default") == "pissa":
            raise SystemExit(
                f"resuming a pissa run but {directory} has no "
                f"pissa_init.safetensors -- the frozen offsets cannot be "
                f"recovered from the converted adapter. Was this checkpoint "
                f"written by an --init-lora pissa run?")
        else:
            path = os.path.join(directory, "adapter_model.safetensors")
            # adapter_model.safetensors holds the per-linear LoRA; it may be absent
            # for a checkpoint that only trained the embed/head (--lora-embed/
            # --lora-head or --train-embeddings/--train-head). The per-linear loop
            # below still raises if this model HAS per-linear targets but the
            # file/tensors are missing.
            state = load_file(path) if os.path.exists(path) else {}

            for w in self._wrappers:
                if w.r <= 0:
                    continue
                key = f"base_model.model.{w.key}"
                ak, bk = f"{key}.lora_A.weight", f"{key}.lora_B.weight"
                if ak not in state or bk not in state:
                    if id(w) in mtp_ids:
                        fresh_mtp += 1
                        continue
                    raise KeyError(f"checkpoint missing tensors for {w.key} ({ak})")
                a = state[ak].t()  # [r, in] -> [in, r]
                b = state[bk].t()  # [out, r] -> [r, out]
                if a.shape != w.lora_a.shape or b.shape != w.lora_b.shape:
                    raise ValueError(
                        f"adapter shape mismatch for {w.key}: checkpoint "
                        f"a{tuple(a.shape)}/b{tuple(b.shape)} vs model "
                        f"a{tuple(w.lora_a.shape)}/b{tuple(w.lora_b.shape)} "
                        f"-- do --r/--targets match the checkpoint?"
                    )
                with torch.no_grad():
                    w.lora_a.copy_(a.to(w.lora_a.dtype).to(w.lora_a.device))
                    w.lora_b.copy_(b.to(w.lora_b.dtype).to(w.lora_b.device))
                dropped_pad += w.zero_padding_()
                loaded += 1

        # Restore fully-trained embed/head if present and currently enabled.
        restored_extra = 0
        ms_path = os.path.join(directory, "modules_to_save.safetensors")
        if os.path.exists(ms_path) and (self.embed_weight is not None
                                        or self.head_weight is not None):
            ms = load_file(ms_path)
            with torch.no_grad():
                if self.embed_weight is not None and "model.embed_tokens.weight" in ms:
                    e = ms["model.embed_tokens.weight"]            # [V, d]
                    self.embed_weight.copy_(e.to(self.embed_weight.dtype).to(self.embed_weight.device))
                    restored_extra += 1
                if self.head_weight is not None and "lm_head.weight" in ms:
                    h = ms["lm_head.weight"].t()                   # [V,d] -> [d,V]
                    self.head_weight.copy_(h.to(self.head_weight.dtype).to(self.head_weight.device))
                    restored_extra += 1
            print(f" -- resumed modules_to_save from {directory}")

        # Restore embed/head LoRA if present and currently enabled.
        ml_path = os.path.join(directory, "lora_modules.safetensors")
        if os.path.exists(ml_path) and (self.embed_lora_a is not None
                                        or self.head_lora_a is not None):
            ml = load_file(ml_path)
            with torch.no_grad():
                if self.embed_lora_a is not None and "embed_tokens.lora_a" in ml:
                    self.embed_lora_a.copy_(ml["embed_tokens.lora_a"].to(
                        self.embed_lora_a.dtype).to(self.embed_lora_a.device))
                    self.embed_lora_b.copy_(ml["embed_tokens.lora_b"].to(
                        self.embed_lora_b.dtype).to(self.embed_lora_b.device))
                    restored_extra += 1
                if self.head_lora_a is not None and "lm_head.lora_a" in ml:
                    self.head_lora_a.copy_(ml["lm_head.lora_a"].to(
                        self.head_lora_a.dtype).to(self.head_lora_a.device))
                    self.head_lora_b.copy_(ml["lm_head.lora_b"].to(
                        self.head_lora_b.dtype).to(self.head_lora_b.device))
                    dropped_pad += zero_lora_padding_(
                        self.head_lora_a, self.head_lora_b, *self._head_lora_real)
                    restored_extra += 1
            print(f" -- resumed embed/head LoRA from {directory}")
        if dropped_pad > 0.0:
            print(f" -- WARNING: {directory} was trained before the EXL3 padding "
                  f"region was pinned to zero; dropped adapter weight outside the "
                  f"real layers (sum of squares {dropped_pad:.3e}). The resumed "
                  f"adapter is not the same function as the checkpoint.")

        # Restore trained token rows if present and currently enabled. The id
        # set must match (the rows are positional); a different set is a
        # config change, not a resume.
        tt_path = os.path.join(directory, "trainable_tokens.safetensors")
        if os.path.exists(tt_path) and getattr(self, "token_rows", None) is not None:
            tt = load_file(tt_path)
            saved_ids = tt["embed_tokens.token_ids"].tolist()
            if saved_ids != self.token_ids.tolist():
                raise ValueError(
                    f"trainable_tokens in {directory} ({len(saved_ids)} ids) do not "
                    f"match the current set ({len(self.token_ids)} ids); resume with "
                    f"the same --trainable-tokens")
            with torch.no_grad():
                self.token_rows.copy_(tt["embed_tokens.rows"].to(
                    self.token_rows.dtype).to(self.token_rows.device))
                if self.trainable_tokens_head == "separate" and "lm_head.rows" in tt:
                    self.head_token_rows.copy_(tt["lm_head.rows"].to(
                        self.head_token_rows.dtype).to(self.head_token_rows.device))
            restored_extra += 1
            print(f" -- resumed {len(saved_ids)} trained token rows from {directory}")

        # Fully-trained PLE tensors (train_ple): by checkpoint tensor name.
        ple_path = os.path.join(directory, "ple_modules.safetensors")
        if os.path.exists(ple_path) and self.ple_named_parameters():
            ps = load_file(ple_path)
            n_ple = 0
            with torch.no_grad():
                for name, prm in self.ple_named_parameters():
                    if name in ps:
                        prm.copy_(ps[name].to(prm.dtype).to(prm.device).view_as(prm))
                        n_ple += 1
            restored_extra += n_ple
            print(f" -- resumed {n_ple} PLE tensors from {directory}")
        # Trained n-gram row deltas (train_ngram_rows): the saved rows are a
        # SUBSET (only the moved rows); they land in their slots when the row
        # set is allocated (init_ngram_rows adds them to the set), or now if
        # it already is -- then every saved row must be in it.
        ng_path = os.path.join(directory, "ngram_rows.safetensors")
        if os.path.exists(ng_path) and getattr(self, "train_ngram_rows", False):
            ng = load_file(ng_path)
            uids, delta = ng["ngram.uids"].to(torch.long), ng["ngram.delta"].to(torch.float32)
            if self.ngram_rows is None:
                self._ngram_pending = (uids, delta)
            else:
                slots = self._ngram_slot_lookup(uids)
                if not bool((slots >= 0).all()):
                    raise ValueError(
                        f"{int((slots < 0).sum())} of the {int(uids.numel())} n-gram rows in "
                        f"{directory} are not in the allocated row set; pass them to "
                        f"init_ngram_rows(extra_uids=...) (the trainer does this on resume)")
                with torch.no_grad():
                    self.ngram_rows.data[slots.to(self.ngram_rows.device)] = \
                        delta.to(self.ngram_rows.dtype).to(self.ngram_rows.device)
            restored_extra += 1
            print(f" -- resumed {int(uids.numel())} n-gram row deltas from {directory}")

        if loaded == 0 and restored_extra == 0:
            raise ValueError("No trainable adapters matched the checkpoint.")


        if fresh_mtp:
            print(f" -- note: {directory} carries no MTP head adapters; {fresh_mtp} "
                  f"MTP wrappers start from init (the head is fitted fresh to "
                  f"the resumed trunk).")
        print(f" -- resumed {loaded} adapters from {directory} (optimizer state not restored)")
        return loaded
