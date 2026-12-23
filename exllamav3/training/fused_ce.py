"""
Fused linear cross-entropy for memory-efficient LM-head training.

The LM head is the single biggest activation-memory spike in LLM
fine-tuning: materialising logits of shape ``[tokens, vocab]`` (plus their
gradient) for a 128k+ vocabulary dwarfs everything else. This module computes
the cross-entropy loss and the gradient w.r.t. the hidden states **without
ever holding the full logit tensor**, by streaming over token chunks.

Assumptions matching QLoRA:
  * the LM-head weight is **frozen** (no LoRA on the head), so we only need
    the gradient w.r.t. the hidden states, not w.r.t. the weight. This lets
    us recompute the (dequantized) head weight in the backward instead of
    storing it -- a head weight can be ~1 GB on its own.
  * weight orientation is ``logits = hidden @ W`` with ``W`` of shape
    ``[hidden, vocab]`` -- exactly what ``LinearEXL3.get_weight_tensor()``
    returns.

The core ``FusedLinearCrossEntropy`` autograd Function is gradchecked in
``tests/test_fused_ce.py`` against ``torch.nn.functional.cross_entropy``.
"""

from __future__ import annotations
from typing import Callable, Optional
import torch
import torch.nn.functional as F


WeightFn = Callable[[], torch.Tensor]

DEFAULT_CHUNK = 1024
IGNORE_INDEX = -100


def _validate_and_count_labels(
    labels: torch.Tensor,
    ignore_index: int,
    vocab_size: int,
) -> tuple[torch.Tensor, int]:
    """Return ``(valid_mask, denom)`` and reject non-ignored targets outside
    ``[0, vocab_size)`` with a single host sync (M04)."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    valid = labels != ignore_index
    bad = valid & ((labels < 0) | (labels >= vocab_size))
    m, n_bad = torch.stack((valid.sum(), bad.sum())).tolist()
    if n_bad:
        first_bad = int(labels[bad][0].item())
        raise IndexError(
            f"Target {first_bad} is out of bounds for vocab_size {vocab_size}"
        )
    return valid, max(int(m), 1)


class FusedLinearCrossEntropy(torch.autograd.Function):
    """
    loss = cross_entropy(hidden @ weight, labels), computed chunked over the
    token dimension. Returns a scalar. Gradient is provided for ``hidden``
    only; the head weight is treated as a frozen constant.

    ``softcap`` > 0 applies Gemma-style final-logit tanh softcapping,
    ``z -> cap * tanh(z / cap)``, inside each logits tile. The cap is
    elementwise, so it composes with both the token and vocab chunking; the
    backward multiplies the CE logit-gradient by the tanh Jacobian
    ``1 - (z_capped / cap)^2`` before the transposed matmul.

    ``reduction``: ``"mean"`` (default) returns the scalar mean over the
    supervised tokens -- the training loss, exact old behavior. ``"none"``
    returns the per-token NLL vector ``[N]`` (zeros at ignored positions),
    still streamed (the ``[tokens, vocab]`` logits are never materialized) --
    the building block for per-sequence log-probabilities (DPO / KTO). The
    backward then takes a per-token ``grad_output`` instead of a scalar.
    """

    # Dtype scheme (Session 11, audit item A4): the matmul runs in the WEIGHT's
    # own dtype when it is half/bf16 -- the full [d, V] head is never upcast to
    # fp32 (that copy was ~1 GB on a 128k vocab / ~4 GB on Gemma's 262k, and the
    # old code re-created it on every token chunk). The matmul accumulates in
    # fp32 internally; only the [chunk, V] logits tile is upcast for a stable
    # softmax -- the same head-dtype contract the materialized supervised-
    # position path settled on in #118. Full-precision (fp32/fp64) weights keep
    # the exact old math, so the fp64 gradcheck is bit-unaffected. For half
    # weights the loss/grad move within the half-precision noise band (parity
    # test: test_fused_ce.test_low_precision_weight_parity).

    @staticmethod
    def _mm_dtype(hidden, weight):
        """(matmul dtype, softmax/statistics dtype) per the scheme above."""
        stat = torch.promote_types(hidden.dtype, torch.float32)
        low = weight.dtype in (torch.float16, torch.bfloat16)
        return (weight.dtype if low else stat), stat

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,        # [N, d]  (already flattened + aligned)
        labels: torch.Tensor,        # [N]
        weight_fn: WeightFn,         # () -> [d, V]  (frozen)
        chunk: int,
        ignore_index: int,
        softcap: float,              # > 0: cap * tanh(logits / cap)
        reduction: str,              # "mean" (scalar) | "none" (per-token [N])
        temperature: float = 1.0,    # > 0: divide logits by temperature before softmax
        vocab_limit: int = 0,        # > 0: mask columns [vocab_limit:] to -inf (M03)
    ) -> torch.Tensor:
        weight = weight_fn()
        n, d = hidden.shape
        raw_vocab = weight.shape[1]
        if reduction not in ("mean", "none"):
            raise ValueError(f"unsupported reduction {reduction!r}")
        temp = float(temperature)
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        inv_temp = 1.0 / temp
        v_lim = int(vocab_limit or 0)
        eff_vocab = v_lim if (0 < v_lim < raw_vocab) else raw_vocab
        cap = float(softcap or 0.0)
        mm_dtype, stat_dtype = FusedLinearCrossEntropy._mm_dtype(hidden, weight)
        w = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)

        valid, denom = _validate_and_count_labels(labels, ignore_index, eff_vocab)

        per_token = (hidden.new_zeros((n,), dtype=stat_dtype)
                     if reduction == "none" else None)
        loss_sum = hidden.new_zeros((), dtype=stat_dtype)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            lbl_c = labels[start:end]
            valid_c = valid[start:end]
            if not bool(valid_c.any()):
                continue
            h_c = hidden[start:end].to(mm_dtype)
            logits_c = (h_c @ w).to(stat_dtype)                 # [c, V] tile only
            if cap:
                logits_c = cap * torch.tanh(logits_c / cap)
            if eff_vocab < raw_vocab:
                logits_c[:, eff_vocab:] = float("-inf")
            if inv_temp != 1.0:
                logits_c = logits_c * inv_temp
            logp_c = F.log_softmax(logits_c, dim=-1)
            safe_lbl = torch.where(valid_c, lbl_c, torch.zeros_like(lbl_c))
            nll = -logp_c.gather(-1, safe_lbl.unsqueeze(-1)).squeeze(-1)  # [c]
            nll = torch.where(valid_c, nll, torch.zeros_like(nll))
            if per_token is not None:
                per_token[start:end] = nll
            else:
                loss_sum = loss_sum + nll.sum()

        ctx.save_for_backward(hidden, labels)
        ctx.weight_fn = weight_fn
        ctx.chunk = chunk
        ctx.ignore_index = ignore_index
        ctx.denom = denom
        ctx.softcap = cap
        ctx.reduction = reduction
        ctx.inv_temp = inv_temp
        ctx.eff_vocab = eff_vocab
        if per_token is not None:
            return per_token.to(hidden.dtype)
        return (loss_sum / denom).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, labels = ctx.saved_tensors
        weight = ctx.weight_fn()                 # recomputed, not stored
        chunk = ctx.chunk
        ignore_index = ctx.ignore_index
        denom = ctx.denom
        cap = ctx.softcap
        per_token = ctx.reduction == "none"
        inv_temp = ctx.inv_temp
        eff_vocab = ctx.eff_vocab
        n, d = hidden.shape
        raw_vocab = weight.shape[1]

        mm_dtype, stat_dtype = FusedLinearCrossEntropy._mm_dtype(hidden, weight)
        w = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        grad_hidden = torch.empty_like(hidden, dtype=stat_dtype)
        g_scale = grad_output.to(stat_dtype)     # scalar (mean) or [N] (none)

        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            lbl_c = labels[start:end]
            valid_c = (lbl_c != ignore_index)
            if not bool(valid_c.any()):
                grad_hidden[start:end].zero_()
                continue
            h_c = hidden[start:end].to(mm_dtype)

            logits_c = (h_c @ w).to(stat_dtype)                 # [c, V]
            jac_c = None
            if cap:
                logits_c = cap * torch.tanh(logits_c / cap)
                # Compute softcap Jacobian BEFORE masking padded cols to -inf
                # and BEFORE temperature scaling so 0 * (-inf) = NaN cannot occur.
                jac_c = 1.0 - (logits_c / cap) ** 2
            if eff_vocab < raw_vocab:
                logits_c[:, eff_vocab:] = float("-inf")
            if inv_temp != 1.0:
                logits_c = logits_c * inv_temp
            probs_c = torch.softmax(logits_c, dim=-1)           # [c, V] fp32
            # grad wrt logits = (softmax - onehot), zeroed on ignored.
            # Keep unnormalized before the mm_dtype matmul so fp16 weights
            # don't underflow probabilities when denom is large or per-token
            # upstream weights (g_scale) are small (M01 / R2-01).
            safe_lbl = torch.where(valid_c, lbl_c, torch.zeros_like(lbl_c))
            probs_c.scatter_add_(
                -1, safe_lbl.unsqueeze(-1),
                torch.full_like(safe_lbl, -1.0, dtype=stat_dtype).unsqueeze(-1),
            )
            probs_c = torch.where(valid_c.unsqueeze(-1), probs_c,
                                  torch.zeros_like(probs_c))
            if jac_c is not None:
                probs_c = probs_c * jac_c
            # The grad matmul also runs in the weight's dtype (probs cast down),
            # accumulating into the fp32 grad buffer -- same precision class as
            # every other matmul in a bf16 training step.
            gh = (probs_c.to(mm_dtype) @ w.t()).to(stat_dtype)
            if per_token:
                g_c = torch.where(valid_c, g_scale[start:end],
                                  torch.zeros_like(g_scale[start:end]))
                grad_hidden[start:end] = gh * (g_c * inv_temp).unsqueeze(-1)
            else:
                grad_hidden[start:end] = gh * (g_scale * inv_temp / denom)

        return (grad_hidden.to(hidden.dtype),
                None, None, None, None, None, None, None, None)


WeightSliceFn = Callable[[int, int], torch.Tensor]   # (n_start, n_features) -> [d, n_features]

DEFAULT_VOCAB_CHUNK = 32768


class FusedLinearCrossEntropyVocabChunked(torch.autograd.Function):
    """
    Same loss/grad as :class:`FusedLinearCrossEntropy`, but the head weight is
    reconstructed and matmul'd in **vocab-column chunks** so the full
    ``[d, vocab]`` weight (and its fp32 upcast + the ``[tokens, vocab]`` logits)
    is never held at once -- only ``[d, vocab_chunk]`` and ``[token_chunk,
    vocab_chunk]`` tiles. This bounds the memory spike on the output device for
    big-vocabulary models (e.g. Gemma's 262k head), where the one-shot
    reconstruction is the dominant peak.

    The loop is **vocab-outer, token-inner**: each vocab chunk's weight is
    reconstructed exactly once per forward and once per backward (an online
    softmax carries per-token running max/sum across chunks), so the total
    reconstruction work equals the single-shot path -- no extra dequant cost.
    Head is frozen (gradient for ``hidden`` only). Gradchecked in
    ``tests/test_fused_ce.py`` against ``F.cross_entropy``.

    ``softcap`` > 0 applies Gemma-style final-logit tanh softcapping per
    ``[token_chunk, vocab_chunk]`` tile (the cap is elementwise, so the online
    softmax statistics over capped tiles are exact); the backward chains the
    tanh Jacobian ``1 - (z_capped / cap)^2`` into the logit gradient.

    ``reduction``: ``"mean"`` (scalar over supervised tokens, exact old
    behavior) or ``"none"`` (per-token NLL vector ``[N]``, zeros at ignored
    positions -- for per-sequence log-probabilities; the backward then takes a
    per-token ``grad_output``).
    """

    @staticmethod
    def forward(ctx, hidden, labels, weight_slice_fn, vocab_size, vocab_chunk,
                token_chunk, ignore_index, granularity, softcap, reduction,
                temperature=1.0, vocab_limit=0):
        n, d = hidden.shape
        if reduction not in ("mean", "none"):
            raise ValueError(f"unsupported reduction {reduction!r}")
        temp = float(temperature)
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        inv_temp = 1.0 / temp
        v_lim = int(vocab_limit or 0)
        eff_vocab = v_lim if (0 < v_lim < vocab_size) else vocab_size
        cap = float(softcap or 0.0)
        compute_dtype = torch.promote_types(hidden.dtype, torch.float32)
        # Vocab chunk size must be a multiple of the reconstruction granularity
        # (so an EXL3 slice stays had_n-aligned); round, keep >= granularity.
        vc = max(granularity, (vocab_chunk // granularity) * granularity)

        valid, denom = _validate_and_count_labels(labels, ignore_index, eff_vocab)

        neg_inf = torch.finfo(compute_dtype).min
        run_max = hidden.new_full((n,), neg_inf, dtype=compute_dtype)   # running max [N]
        run_sum = hidden.new_zeros((n,), dtype=compute_dtype)           # running sum-exp [N]
        tgt_logit = hidden.new_zeros((n,), dtype=compute_dtype)         # target logit [N]
        # Matmul in the weight slice's own dtype when it is half/bf16 (no fp32
        # copy of the slice; only the [tc, vw] logits tile is upcast) -- same
        # scheme as FusedLinearCrossEntropy._mm_dtype. h_all is cached in the
        # matmul dtype once the first slice reveals it.
        h_all = None

        for v0 in range(0, eff_vocab, vc):
            v1 = min(v0 + vc, vocab_size)
            valid_cols = min(v1, eff_vocab) - v0
            w_v = weight_slice_fn(v0, v1 - v0)                          # [d, vw]
            if w_v.dtype not in (torch.float16, torch.bfloat16):
                w_v = w_v.to(compute_dtype)
            if h_all is None or h_all.dtype != w_v.dtype:
                h_all = hidden.to(w_v.dtype)
            for t0 in range(0, n, token_chunk):
                t1 = min(t0 + token_chunk, n)
                logits = (h_all[t0:t1] @ w_v).to(compute_dtype)        # [tc, vw]
                if cap:
                    logits = cap * torch.tanh(logits / cap)
                if valid_cols < logits.shape[-1]:
                    logits[:, valid_cols:] = float("-inf")
                if inv_temp != 1.0:
                    logits = logits * inv_temp
                # Online-softmax running stats over the vocab dimension.
                chunk_max = logits.max(dim=-1).values                  # [tc]
                new_max = torch.maximum(run_max[t0:t1], chunk_max)
                run_sum[t0:t1] = (run_sum[t0:t1] * torch.exp(run_max[t0:t1] - new_max)
                                  + torch.exp(logits - new_max.unsqueeze(-1)).sum(dim=-1))
                run_max[t0:t1] = new_max
                # Capture the target logit for tokens whose label is in this chunk.
                lbl = labels[t0:t1]
                valid_c = valid[t0:t1]
                in_chunk = valid_c & (lbl >= v0) & (lbl < v0 + valid_cols)
                local = torch.where(in_chunk, lbl - v0, torch.zeros_like(lbl))
                got = logits.gather(-1, local.unsqueeze(-1)).squeeze(-1)
                tgt_logit[t0:t1] = torch.where(in_chunk, got, tgt_logit[t0:t1])
            # Release before reconstructing the next tile (the RHS of an
            # assignment otherwise runs while the previous tile is still live).
            del w_v

        lse = run_max + torch.log(run_sum)                              # [N]
        nll = torch.where(valid, lse - tgt_logit, torch.zeros_like(lse))

        ctx.save_for_backward(hidden, labels, lse)
        ctx.weight_slice_fn = weight_slice_fn
        ctx.vocab_size = vocab_size
        ctx.eff_vocab = eff_vocab
        ctx.vc = vc
        ctx.token_chunk = token_chunk
        ctx.ignore_index = ignore_index
        ctx.denom = denom
        ctx.softcap = cap
        ctx.reduction = reduction
        ctx.inv_temp = inv_temp
        if reduction == "none":
            return nll.to(hidden.dtype)
        return (nll.sum() / denom).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, labels, lse = ctx.saved_tensors
        weight_slice_fn = ctx.weight_slice_fn
        vocab_size, eff_vocab, vc = ctx.vocab_size, ctx.eff_vocab, ctx.vc
        token_chunk = ctx.token_chunk
        ignore_index = ctx.ignore_index
        denom = ctx.denom
        cap = ctx.softcap
        per_token = ctx.reduction == "none"
        inv_temp = ctx.inv_temp
        n, d = hidden.shape

        compute_dtype = torch.promote_types(hidden.dtype, torch.float32)
        h_all = None                       # cached in the matmul dtype (see forward)
        g_scale = grad_output.to(compute_dtype)  # scalar (mean) or [N] (none)
        grad_hidden = hidden.new_zeros((n, d), dtype=compute_dtype)
        valid = (labels != ignore_index)

        # Same vocab-outer order: reconstruct each weight chunk once, accumulate
        # grad_hidden += (softmax - onehot)/denom @ W_v^T over chunks. softmax for
        # this chunk = exp(logits - lse) (lse is the full-vocab normalizer saved
        # in forward), so no second normalization pass is needed.
        for v0 in range(0, eff_vocab, vc):
            v1 = min(v0 + vc, vocab_size)
            valid_cols = min(v1, eff_vocab) - v0
            w_v = weight_slice_fn(v0, v1 - v0)                          # [d, vw]
            if w_v.dtype not in (torch.float16, torch.bfloat16):
                w_v = w_v.to(compute_dtype)
            if h_all is None or h_all.dtype != w_v.dtype:
                h_all = hidden.to(w_v.dtype)
            for t0 in range(0, n, token_chunk):
                t1 = min(t0 + token_chunk, n)
                valid_c = valid[t0:t1]
                if not bool(valid_c.any()):
                    continue
                logits = (h_all[t0:t1] @ w_v).to(compute_dtype)        # [tc, vw]
                jac_c = None
                if cap:
                    logits = cap * torch.tanh(logits / cap)
                    jac_c = 1.0 - (logits / cap) ** 2
                if valid_cols < logits.shape[-1]:
                    logits[:, valid_cols:] = float("-inf")
                if inv_temp != 1.0:
                    logits = logits * inv_temp
                p = torch.exp(logits - lse[t0:t1].unsqueeze(-1))       # softmax slice
                lbl = labels[t0:t1]
                in_chunk = valid_c & (lbl >= v0) & (lbl < v0 + valid_cols)
                local = torch.where(in_chunk, lbl - v0, torch.zeros_like(lbl))
                # Subtract the one-hot target inside this chunk.
                onehot = torch.zeros_like(p)
                onehot.scatter_(-1, local.unsqueeze(-1),
                                in_chunk.to(p.dtype).unsqueeze(-1))
                p = p - onehot
                p = torch.where(valid_c.unsqueeze(-1), p, torch.zeros_like(p))
                if jac_c is not None:
                    p = p * jac_c
                # Grad matmul in the weight's dtype, fp32 accumulation buffer.
                # Scaling by 1/denom, inv_temp, or per-token g_scale happens in
                # fp32 AFTER the matmul to avoid fp16 subnormal underflow.
                gh = (p.to(w_v.dtype) @ w_v.t()).to(compute_dtype)
                grad_hidden[t0:t1] += gh
            del w_v

        if per_token:
            g_valid = torch.where(valid, g_scale, torch.zeros_like(g_scale))
            grad_hidden *= (g_valid * inv_temp).unsqueeze(-1)
        else:
            grad_hidden *= (g_scale * inv_temp / denom)
        return (grad_hidden.to(hidden.dtype),
                None, None, None, None, None, None, None, None, None, None, None)


class TrainableHeadCrossEntropy(torch.autograd.Function):
    """Token-chunked cross-entropy for trainable / LoRA / row-overridden LM heads.

    Computes ``F.cross_entropy(logits, targets, reduction="mean")`` over the
    already-filtered supervised rows ``hidden [M, d]`` where::

        logits = hidden @ W + lora_scale * ((hidden @ ha) @ hb)
        if head_token_rows is not None:
            logits[:, token_ids] = hidden @ head_token_rows.T
        if softcap > 0:
            logits = softcap * tanh(logits / softcap)

    Never materializes the full ``[M, V]`` logits tensor and never computes the
    softmax or ``(softmax - onehot) / M`` logit-gradient in FP16: per-tile
    softmax/CE runs in ``stat_dtype`` (FP32/FP64) and the ``1 / M`` scaling is
    applied in ``stat_dtype`` *after* projecting unnormalized ``(softmax - onehot)``
    through ``W``, eliminating FP16 subnormal underflow on EXL3 heads (M21).
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,                # [M, d] (valid supervised rows)
        targets: torch.Tensor,               # [M]
        w_param: Optional[torch.Tensor],     # [d, V] trainable Parameter, or None
        ha: Optional[torch.Tensor],          # [d, r] head_lora_a, or None
        hb: Optional[torch.Tensor],          # [r, V] head_lora_b, or None
        htr: Optional[torch.Tensor],         # [n_tok, d] head_token_rows, or None
        token_ids: Optional[torch.Tensor],   # [n_tok] long, or None
        w_frozen: Optional[torch.Tensor],    # [d, V] frozen weight when w_param is None
        lora_scale: float,
        chunk: int,
        softcap: float,
        vocab_limit: int = 0,
    ) -> torch.Tensor:
        w = w_param if w_param is not None else w_frozen
        assert w is not None, "either w_param or w_frozen must be provided"
        m, _ = hidden.shape
        raw_vocab = w.shape[1]
        v_lim = int(vocab_limit or 0)
        eff_vocab = v_lim if (0 < v_lim < raw_vocab) else raw_vocab
        if eff_vocab <= 0:
            raise ValueError(f"vocab_size must be positive, got {eff_vocab}")
        if m == 0:
            ctx.save_for_backward(hidden, targets, w_param, ha, hb, htr, token_ids)
            ctx.w_frozen = w_frozen
            ctx.lora_scale = float(lora_scale)
            ctx.tc = 1
            ctx.softcap = float(softcap or 0.0)
            ctx.eff_vocab = eff_vocab
            return hidden.new_zeros((), dtype=hidden.dtype)

        bad = (targets < 0) | (targets >= eff_vocab)
        if bool(bad.any()):
            first_bad = int(targets[bad][0].item())
            raise IndexError(
                f"Target {first_bad} is out of bounds for vocab_size {eff_vocab}"
            )

        stat_dtype = torch.promote_types(hidden.dtype, torch.float32)
        mm_dtype = (w.dtype if w.dtype in (torch.float16, torch.bfloat16)
                    else stat_dtype)
        w_mm = w if w.dtype == mm_dtype else w.to(mm_dtype)
        cap = float(softcap or 0.0)
        # Bound per-tile fp32 logits buffer to ~128 MB (32M elements).
        tc = max(1, min(int(chunk), max(1, (32 * 1024 * 1024) // raw_vocab)))

        ha_s = ha.to(stat_dtype) if ha is not None else None
        hb_s = hb.to(stat_dtype) if hb is not None else None
        htr_s = htr.to(stat_dtype) if htr is not None else None

        loss_sum = hidden.new_zeros((), dtype=stat_dtype)
        for t0 in range(0, m, tc):
            t1 = min(t0 + tc, m)
            h_c = hidden[t0:t1]
            logits_c = (h_c.to(mm_dtype) @ w_mm).to(stat_dtype)
            if ha_s is not None and hb_s is not None:
                h_s = h_c.to(stat_dtype)
                logits_c = logits_c + (lora_scale * ((h_s @ ha_s) @ hb_s))
            if htr_s is not None:
                h_s = h_c.to(stat_dtype)
                cols = h_s @ htr_s.t()
                logits_c.index_copy_(1, token_ids, cols)
            if cap:
                logits_c = cap * torch.tanh(logits_c / cap)
            if eff_vocab < raw_vocab:
                logits_c[:, eff_vocab:] = float("-inf")
            loss_sum = loss_sum + F.cross_entropy(
                logits_c, targets[t0:t1], reduction="sum"
            )

        ctx.save_for_backward(hidden, targets, w_param, ha, hb, htr, token_ids)
        ctx.w_frozen = w_frozen
        ctx.lora_scale = float(lora_scale)
        ctx.tc = tc
        ctx.softcap = cap
        ctx.eff_vocab = eff_vocab
        return (loss_sum / m).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, targets, w_param, ha, hb, htr, token_ids = ctx.saved_tensors
        w = w_param if w_param is not None else ctx.w_frozen
        lora_scale = ctx.lora_scale
        tc = ctx.tc
        cap = ctx.softcap
        eff_vocab = ctx.eff_vocab
        raw_vocab = w.shape[1]
        m, _ = hidden.shape

        need_hs = ctx.needs_input_grad[0]
        need_w = (w_param is not None) and ctx.needs_input_grad[2]
        need_ha = (ha is not None) and ctx.needs_input_grad[3]
        need_hb = (hb is not None) and ctx.needs_input_grad[4]
        need_htr = (htr is not None) and ctx.needs_input_grad[5]

        if m == 0:
            return (
                torch.zeros_like(hidden) if need_hs else None,
                None,
                torch.zeros_like(w_param) if need_w else None,
                torch.zeros_like(ha) if need_ha else None,
                torch.zeros_like(hb) if need_hb else None,
                torch.zeros_like(htr) if need_htr else None,
                None, None, None, None, None, None,
            )

        stat_dtype = torch.promote_types(hidden.dtype, torch.float32)
        mm_dtype = (w.dtype if w.dtype in (torch.float16, torch.bfloat16)
                    else stat_dtype)
        w_mm = w if w.dtype == mm_dtype else w.to(mm_dtype)
        inv_m = grad_output.to(stat_dtype) / m

        grad_hs = torch.zeros_like(hidden, dtype=stat_dtype) if need_hs else None
        if need_w:
            gw_dtype = stat_dtype if w.dtype == torch.float16 else w.dtype
            grad_w = torch.zeros_like(w, dtype=gw_dtype)
        else:
            grad_w = None
        grad_ha = torch.zeros_like(ha, dtype=stat_dtype) if need_ha else None
        grad_hb = torch.zeros_like(hb, dtype=stat_dtype) if need_hb else None
        grad_htr = torch.zeros_like(htr, dtype=stat_dtype) if need_htr else None

        ha_s = ha.to(stat_dtype) if ha is not None else None
        hb_s = hb.to(stat_dtype) if hb is not None else None
        htr_s = htr.to(stat_dtype) if htr is not None else None

        for t0 in range(0, m, tc):
            t1 = min(t0 + tc, m)
            h_c = hidden[t0:t1]
            h_mm = h_c.to(mm_dtype)
            h_s = h_c.to(stat_dtype)
            logits_c = (h_mm @ w_mm).to(stat_dtype)
            p_c = None
            if ha_s is not None and hb_s is not None:
                p_c = h_s @ ha_s
                logits_c = logits_c + (lora_scale * (p_c @ hb_s))
            if htr_s is not None:
                cols = h_s @ htr_s.t()
                logits_c.index_copy_(1, token_ids, cols)
            jac_c = None
            if cap:
                logits_c = cap * torch.tanh(logits_c / cap)
                jac_c = 1.0 - (logits_c / cap) ** 2
            if eff_vocab < raw_vocab:
                logits_c[:, eff_vocab:] = float("-inf")

            probs_c = torch.softmax(logits_c, dim=-1)
            tgt_c = targets[t0:t1]
            probs_c.scatter_add_(
                -1, tgt_c.unsqueeze(-1),
                torch.full_like(tgt_c, -1.0, dtype=stat_dtype).unsqueeze(-1),
            )
            if jac_c is not None:
                probs_c = probs_c * jac_c

            if htr_s is not None:
                g_cols = probs_c.index_select(1, token_ids)
                if need_htr:
                    grad_htr += (g_cols.t() @ h_s) * inv_m
                if need_hs:
                    grad_hs[t0:t1] += (g_cols @ htr_s) * inv_m
                probs_c.index_fill_(1, token_ids, 0.0)

            if ha_s is not None and hb_s is not None:
                g_p = probs_c @ hb_s.t()
                scale_m = lora_scale * inv_m
                if need_hs:
                    grad_hs[t0:t1] += (g_p @ ha_s.t()) * scale_m
                if need_ha:
                    grad_ha += (h_s.t() @ g_p) * scale_m
                if need_hb:
                    grad_hb += (p_c.t() @ probs_c) * scale_m

            if need_hs or need_w:
                probs_mm = probs_c.to(mm_dtype)
                if need_hs:
                    grad_hs[t0:t1] += (probs_mm @ w_mm.t()).to(stat_dtype) * inv_m
                if need_w:
                    gw_tile = (h_mm.t() @ probs_mm).to(grad_w.dtype)
                    grad_w.add_(gw_tile, alpha=float(inv_m))

        return (
            grad_hs.to(hidden.dtype) if grad_hs is not None else None,
            None,
            grad_w.to(w_param.dtype) if grad_w is not None else None,
            grad_ha.to(ha.dtype) if grad_ha is not None else None,
            grad_hb.to(hb.dtype) if grad_hb is not None else None,
            grad_htr.to(htr.dtype) if grad_htr is not None else None,
            None, None, None, None, None, None,
        )


def trainable_head_cross_entropy(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    *,
    train_head: bool = False,
    head_lora_a: Optional[torch.Tensor] = None,
    head_lora_b: Optional[torch.Tensor] = None,
    lora_scale: float = 1.0,
    head_token_rows: Optional[torch.Tensor] = None,
    token_ids: Optional[torch.Tensor] = None,
    chunk: int = DEFAULT_CHUNK,
    softcap: float = 0.0,
    vocab_limit: int = 0,
) -> torch.Tensor:
    """Convenience entry point for :class:`TrainableHeadCrossEntropy`."""
    w_param = weight if train_head else None
    w_frozen = None if train_head else weight
    return TrainableHeadCrossEntropy.apply(
        hidden, targets, w_param, head_lora_a, head_lora_b,
        head_token_rows, token_ids, w_frozen, lora_scale, chunk, softcap,
        vocab_limit,
    )


def fused_linear_cross_entropy_vocab_chunked(
    hidden: torch.Tensor,
    weight_slice_fn: WeightSliceFn,
    labels: torch.Tensor,
    vocab_size: int,
    vocab_chunk: int = DEFAULT_VOCAB_CHUNK,
    token_chunk: int = DEFAULT_CHUNK,
    ignore_index: int = IGNORE_INDEX,
    granularity: int = 1,
    shift: bool = True,
    softcap: float = 0.0,
    reduction: str = "mean",
    temperature: float = 1.0,
    vocab_limit: int = 0,
) -> torch.Tensor:
    """Vocab-chunked variant of :func:`fused_linear_cross_entropy`.

    :param weight_slice_fn: ``(n_start, n_features) -> [d, n_features]`` returning a
                            column slice of the frozen head weight.
    :param vocab_size:      total vocabulary (output columns).
    :param vocab_chunk:     output-column tile size (rounded down to ``granularity``).
    :param granularity:     required alignment of a slice (e.g. EXL3 ``had_n``=128).
    :param softcap:         final-logit tanh softcap (Gemma); 0 = none.
    :param reduction:       "mean" (scalar loss) or "none" (per-token NLL, shape
                            ``[B*(T-1)]`` after the shift; zeros where ignored).
    :param temperature:     softmax temperature (> 0; 1.0 = unscaled).
    :param vocab_limit:     unpadded logical vocab width (0 = full ``vocab_size``).
    """
    if shift:
        hidden = hidden[:, :-1, :].contiguous()
        labels = labels[:, 1:].contiguous()
    d = hidden.shape[-1]
    hidden_flat = hidden.reshape(-1, d)
    labels_flat = labels.reshape(-1)
    return FusedLinearCrossEntropyVocabChunked.apply(
        hidden_flat, labels_flat, weight_slice_fn, vocab_size, vocab_chunk,
        token_chunk, ignore_index, granularity, softcap, reduction,
        temperature, vocab_limit,
    )


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight_fn: WeightFn,
    labels: torch.Tensor,
    chunk: int = DEFAULT_CHUNK,
    ignore_index: int = IGNORE_INDEX,
    shift: bool = True,
    softcap: float = 0.0,
    reduction: str = "mean",
    temperature: float = 1.0,
    vocab_limit: int = 0,
) -> torch.Tensor:
    """
    Convenience wrapper that handles the causal-LM label shift and flattening.

    :param hidden:      ``[B, T, d]`` hidden states from the backbone.
    :param weight_fn:   callable returning the frozen head weight ``[d, V]``
                        (e.g. ``lambda: lm_head.inner.get_weight_tensor()``).
    :param labels:      ``[B, T]`` token ids, ``ignore_index`` where masked.
    :param shift:       if True, predict token ``t+1`` from hidden at ``t``
                        (standard causal shift).
    :param softcap:     final-logit tanh softcap (Gemma); 0 = none.
    :param reduction:   "mean" (scalar loss) or "none" (per-token NLL, shape
                        ``[B*(T-1)]`` after the shift; zeros where ignored).
    :param temperature: softmax temperature (> 0; 1.0 = unscaled).
    :param vocab_limit: unpadded logical vocab width (0 = full head width).
    """
    if shift:
        hidden = hidden[:, :-1, :].contiguous()
        labels = labels[:, 1:].contiguous()
    d = hidden.shape[-1]
    hidden_flat = hidden.reshape(-1, d)
    labels_flat = labels.reshape(-1)
    return FusedLinearCrossEntropy.apply(
        hidden_flat, labels_flat, weight_fn, chunk, ignore_index, softcap,
        reduction, temperature, vocab_limit,
    )


# ---------------------------------------------------------------------------
# Streaming Top-K KL distillation (exact full-vocab normalization)
# ---------------------------------------------------------------------------
#
# Speculative-decoding MTP heads want to match the target model's distribution
# p_target(· | x) rather than chase low-probability stochastic tail samples.
# Logging the target model's top-K token ids + logprobs during serving is tiny
# (~64-128 bytes/token) and gives us a clean truncated-support teacher
# distribution q = softmax(topk_logprobs / T) over those K tokens.
#
# Full-vocab normalized KL(q || p_draft) with Hinton T^2 gradient scaling:
#
#   KL_i = T^2 * (sum_k q_{i,k} log q_{i,k}
#                 + logsumexp_v(z_{i,v} / T)
#                 - sum_k q_{i,k} * (z_{i, id_{i,k}} / T))
#
#   d(KL_i) / d(z_{i,v}) = T * (softmax(z_i / T)_v - sum_{k: id_{i,k}=v} q_{i,k})
#
# Structurally identical to FusedLinearCrossEntropy (subtract q at top-K ids
# instead of 1.0 at the single hard label), so both token-chunked and
# vocab-chunked paths stream through the frozen LM head with exact full-vocab
# normalization and never materialize [N, V] logits. At K=1, T=1 this reduces
# bit-for-bit to hard cross-entropy.


def _pad_hidden_to_weight(h: torch.Tensor, w_in: int) -> torch.Tensor:
    if h.shape[-1] < w_in:
        return F.pad(h, (0, w_in - h.shape[-1]))
    return h


class FusedLinearTopKKL(torch.autograd.Function):
    """Streaming token-chunked top-K KL divergence through a frozen LM head."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,          # [N, d]
        labels: torch.Tensor,          # [N] (only != ignore_index is used as mask)
        topk_ids: torch.Tensor,        # [N, K] long
        topk_logprobs: torch.Tensor,   # [N, K] float
        weight_fn: WeightFn,
        chunk: int,
        ignore_index: int,
        softcap: float,
        temperature: float,
        vocab_limit: int = 0,          # > 0: mask columns [vocab_limit:] to -inf
    ) -> torch.Tensor:
        weight = weight_fn()
        n, d = hidden.shape
        w_in = weight.shape[0]
        raw_vocab = weight.shape[1]
        v_lim = int(vocab_limit or 0)
        eff_vocab = v_lim if (0 < v_lim < raw_vocab) else raw_vocab
        cap = float(softcap or 0.0)
        temp = float(temperature)
        assert temp > 0.0, f"temperature must be > 0, got {temp}"
        inv_t = 1.0 / temp
        t2 = temp * temp

        mm_dtype, stat_dtype = FusedLinearCrossEntropy._mm_dtype(hidden, weight)
        w = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)

        valid = labels != ignore_index
        denom = max(int(valid.sum().item()), 1)

        loss_sum = hidden.new_zeros((), dtype=stat_dtype)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            valid_c = valid[start:end]
            if not bool(valid_c.any()):
                continue
            h_c = _pad_hidden_to_weight(hidden[start:end], w_in).to(mm_dtype)
            logits_c = (h_c @ w).to(stat_dtype)                    # [c, V]
            if cap:
                logits_c = cap * torch.tanh(logits_c / cap)
            if eff_vocab < raw_vocab:
                logits_c[:, eff_vocab:] = float("-inf")
            zt = logits_c * inv_t if temp != 1.0 else logits_c
            lse = torch.logsumexp(zt, dim=-1)                      # [c]

            ids_c = topk_ids[start:end].clamp(0, eff_vocab - 1)
            tlp = topk_logprobs[start:end].to(stat_dtype)
            log_q = F.log_softmax(tlp * inv_t if temp != 1.0 else tlp, dim=-1)
            q = torch.exp(log_q)                                   # [c, K]
            tgt_zt = zt.gather(-1, ids_c)                          # [c, K]
            ent_neg = (q * log_q).sum(dim=-1)                      # [c]
            kl = t2 * (ent_neg + lse - (q * tgt_zt).sum(dim=-1))
            kl = torch.where(valid_c, kl, torch.zeros_like(kl))
            loss_sum = loss_sum + kl.sum()

        ctx.save_for_backward(hidden, labels, topk_ids, topk_logprobs)
        ctx.weight_fn = weight_fn
        ctx.chunk = chunk
        ctx.ignore_index = ignore_index
        ctx.denom = denom
        ctx.softcap = cap
        ctx.temperature = temp
        ctx.eff_vocab = eff_vocab
        return (loss_sum / denom).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, labels, topk_ids, topk_logprobs = ctx.saved_tensors
        weight = ctx.weight_fn()
        chunk = ctx.chunk
        ignore_index = ctx.ignore_index
        denom = ctx.denom
        cap = ctx.softcap
        temp = ctx.temperature
        inv_t = 1.0 / temp
        n, d = hidden.shape
        w_in = weight.shape[0]
        raw_vocab = weight.shape[1]
        eff_vocab = ctx.eff_vocab

        mm_dtype, stat_dtype = FusedLinearCrossEntropy._mm_dtype(hidden, weight)
        w = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)
        grad_hidden = torch.empty_like(hidden, dtype=stat_dtype)
        g_scale = grad_output.to(stat_dtype)

        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            valid_c = labels[start:end] != ignore_index
            if not bool(valid_c.any()):
                grad_hidden[start:end].zero_()
                continue
            h_c = _pad_hidden_to_weight(hidden[start:end], w_in).to(mm_dtype)
            logits_c = (h_c @ w).to(stat_dtype)
            jac_c = None
            if cap:
                logits_c = cap * torch.tanh(logits_c / cap)
                # Softcap Jacobian BEFORE masking padded cols to -inf, so
                # 0 * (-inf) = NaN cannot occur.
                jac_c = 1.0 - (logits_c / cap) ** 2
            if eff_vocab < raw_vocab:
                logits_c[:, eff_vocab:] = float("-inf")
            zt = logits_c * inv_t if temp != 1.0 else logits_c
            probs_c = torch.softmax(zt, dim=-1)                    # [c, V]

            ids_c = topk_ids[start:end].clamp(0, eff_vocab - 1)
            tlp = topk_logprobs[start:end].to(stat_dtype)
            q = torch.softmax(tlp * inv_t if temp != 1.0 else tlp, dim=-1)
            probs_c.scatter_add_(-1, ids_c, -q)
            probs_c = torch.where(valid_c.unsqueeze(-1), probs_c,
                                  torch.zeros_like(probs_c))
            probs_c = probs_c * (temp / denom)
            if jac_c is not None:
                probs_c = probs_c * jac_c
            gh = (probs_c.to(mm_dtype) @ w.t()).to(stat_dtype)
            if w_in > d:
                gh = gh[:, :d]
            grad_hidden[start:end] = gh * g_scale

        return (grad_hidden.to(hidden.dtype),
                None, None, None, None, None, None, None, None, None)


class FusedLinearTopKKLVocabChunked(torch.autograd.Function):
    """Vocab-chunked variant of :class:`FusedLinearTopKKL`: exact full-vocab
    normalization with bounded [d, vocab_chunk] weight tiles."""

    @staticmethod
    def forward(ctx, hidden, labels, topk_ids, topk_logprobs,
                weight_slice_fn, vocab_size, vocab_chunk, token_chunk,
                ignore_index, granularity, softcap, temperature,
                vocab_limit=0):
        n, d = hidden.shape
        v_lim = int(vocab_limit or 0)
        eff_vocab = v_lim if (0 < v_lim < vocab_size) else vocab_size
        cap = float(softcap or 0.0)
        temp = float(temperature)
        assert temp > 0.0, f"temperature must be > 0, got {temp}"
        inv_t = 1.0 / temp
        t2 = temp * temp
        compute_dtype = torch.promote_types(hidden.dtype, torch.float32)
        vc = max(granularity, (vocab_chunk // granularity) * granularity)

        valid = labels != ignore_index
        denom = max(int(valid.sum().item()), 1)

        tlp_all = topk_logprobs.to(compute_dtype)
        log_q_all = F.log_softmax(tlp_all * inv_t if temp != 1.0 else tlp_all, dim=-1)
        q_all = torch.exp(log_q_all)                               # [N, K]

        neg_inf = torch.finfo(compute_dtype).min
        run_max = hidden.new_full((n,), neg_inf, dtype=compute_dtype)
        run_sum = hidden.new_zeros((n,), dtype=compute_dtype)
        tgt_weighted = hidden.new_zeros((n,), dtype=compute_dtype)
        h_all = None

        for v0 in range(0, eff_vocab, vc):
            v1 = min(v0 + vc, vocab_size)
            valid_cols = min(v1, eff_vocab) - v0
            w_v = weight_slice_fn(v0, v1 - v0)                     # [w_in, vw]
            if w_v.dtype not in (torch.float16, torch.bfloat16):
                w_v = w_v.to(compute_dtype)
            if h_all is None or h_all.dtype != w_v.dtype or h_all.shape[-1] != w_v.shape[0]:
                h_all = _pad_hidden_to_weight(hidden, w_v.shape[0]).to(w_v.dtype)
            for t0 in range(0, n, token_chunk):
                t1 = min(t0 + token_chunk, n)
                logits = (h_all[t0:t1] @ w_v).to(compute_dtype)    # [tc, vw]
                if cap:
                    logits = cap * torch.tanh(logits / cap)
                if valid_cols < logits.shape[-1]:
                    logits[:, valid_cols:] = float("-inf")
                zt = logits * inv_t if temp != 1.0 else logits
                chunk_max = zt.max(dim=-1).values
                new_max = torch.maximum(run_max[t0:t1], chunk_max)
                run_sum[t0:t1] = (
                    run_sum[t0:t1] * torch.exp(run_max[t0:t1] - new_max)
                    + torch.exp(zt - new_max.unsqueeze(-1)).sum(dim=-1)
                )
                run_max[t0:t1] = new_max

                ids_c = topk_ids[t0:t1]                            # [tc, K]
                in_chunk = (ids_c >= v0) & (ids_c < v0 + valid_cols)
                if bool(in_chunk.any()):
                    local = (ids_c - v0).clamp_(0, valid_cols - 1)
                    got = zt.gather(-1, local)                     # [tc, K]
                    q_c = q_all[t0:t1]
                    tgt_weighted[t0:t1] = tgt_weighted[t0:t1] + (
                        torch.where(in_chunk, q_c * got, torch.zeros_like(got)).sum(dim=-1)
                    )
            del w_v

        lse = run_max + torch.log(run_sum)                         # [N]
        ent_neg = (q_all * log_q_all).sum(dim=-1)
        kl = t2 * (ent_neg + lse - tgt_weighted)
        kl = torch.where(valid, kl, torch.zeros_like(kl))

        ctx.save_for_backward(hidden, labels, topk_ids, q_all, lse)
        ctx.weight_slice_fn = weight_slice_fn
        ctx.vocab_size = vocab_size
        ctx.eff_vocab = eff_vocab
        ctx.vc = vc
        ctx.token_chunk = token_chunk
        ctx.ignore_index = ignore_index
        ctx.denom = denom
        ctx.softcap = cap
        ctx.temperature = temp
        return (kl.sum() / denom).to(hidden.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, labels, topk_ids, q_all, lse = ctx.saved_tensors
        weight_slice_fn = ctx.weight_slice_fn
        vocab_size, eff_vocab, vc = ctx.vocab_size, ctx.eff_vocab, ctx.vc
        token_chunk = ctx.token_chunk
        ignore_index = ctx.ignore_index
        denom = ctx.denom
        cap = ctx.softcap
        temp = ctx.temperature
        inv_t = 1.0 / temp
        n, d = hidden.shape

        compute_dtype = torch.promote_types(hidden.dtype, torch.float32)
        h_all = None
        g_scale = grad_output.to(compute_dtype)
        grad_hidden = hidden.new_zeros((n, d), dtype=compute_dtype)
        valid = labels != ignore_index

        for v0 in range(0, eff_vocab, vc):
            v1 = min(v0 + vc, vocab_size)
            valid_cols = min(v1, eff_vocab) - v0
            w_v = weight_slice_fn(v0, v1 - v0)
            w_in = w_v.shape[0]
            if w_v.dtype not in (torch.float16, torch.bfloat16):
                w_v = w_v.to(compute_dtype)
            if h_all is None or h_all.dtype != w_v.dtype or h_all.shape[-1] != w_in:
                h_all = _pad_hidden_to_weight(hidden, w_in).to(w_v.dtype)
            for t0 in range(0, n, token_chunk):
                t1 = min(t0 + token_chunk, n)
                valid_c = valid[t0:t1]
                if not bool(valid_c.any()):
                    continue
                logits = (h_all[t0:t1] @ w_v).to(compute_dtype)
                jac = None
                if cap:
                    logits = cap * torch.tanh(logits / cap)
                    jac = 1.0 - (logits / cap) ** 2
                if valid_cols < logits.shape[-1]:
                    logits[:, valid_cols:] = float("-inf")
                zt = logits * inv_t if temp != 1.0 else logits
                p = torch.exp(zt - lse[t0:t1].unsqueeze(-1))

                ids_c = topk_ids[t0:t1]
                in_chunk = (ids_c >= v0) & (ids_c < v0 + valid_cols)
                if bool(in_chunk.any()):
                    local = (ids_c - v0).clamp_(0, valid_cols - 1)
                    q_sub = torch.where(in_chunk, q_all[t0:t1],
                                        torch.zeros_like(q_all[t0:t1]))
                    p.scatter_add_(-1, local, -q_sub)

                p = torch.where(valid_c.unsqueeze(-1), p, torch.zeros_like(p))
                p = p * (temp / denom)
                if jac is not None:
                    p = p * jac
                gh = (p.to(w_v.dtype) @ w_v.t()).to(compute_dtype)
                if w_in > d:
                    gh = gh[:, :d]
                grad_hidden[t0:t1] += gh
            del w_v

        grad_hidden *= g_scale
        return (grad_hidden.to(hidden.dtype),
                None, None, None, None, None, None, None, None, None, None, None, None)


def fused_linear_topk_kl(
    hidden: torch.Tensor,
    weight_fn: WeightFn,
    labels: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    chunk: int = DEFAULT_CHUNK,
    ignore_index: int = IGNORE_INDEX,
    shift: bool = True,
    softcap: float = 0.0,
    temperature: float = 1.0,
    vocab_limit: int = 0,
) -> torch.Tensor:
    """Streaming top-K KL distillation through a frozen LM head.

    Alignment matches :func:`fused_linear_cross_entropy`: when ``shift=True``,
    ``hidden[:, :-1]`` predicts ``labels[:, 1:]`` against the target top-K
    distribution ``(topk_ids[:, 1:], topk_logprobs[:, 1:])`` (positions where
    ``labels == ignore_index`` are masked out).
    """
    if shift:
        hidden = hidden[:, :-1, :].contiguous()
        labels = labels[:, 1:].contiguous()
        topk_ids = topk_ids[:, 1:, :].contiguous()
        topk_logprobs = topk_logprobs[:, 1:, :].contiguous()
    d = hidden.shape[-1]
    k = topk_ids.shape[-1]
    return FusedLinearTopKKL.apply(
        hidden.reshape(-1, d),
        labels.reshape(-1),
        topk_ids.reshape(-1, k).long(),
        topk_logprobs.reshape(-1, k),
        weight_fn, chunk, ignore_index, softcap, temperature, vocab_limit,
    )


def fused_linear_topk_kl_vocab_chunked(
    hidden: torch.Tensor,
    weight_slice_fn: WeightSliceFn,
    labels: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    vocab_size: int,
    vocab_chunk: int = DEFAULT_VOCAB_CHUNK,
    token_chunk: int = DEFAULT_CHUNK,
    ignore_index: int = IGNORE_INDEX,
    granularity: int = 1,
    shift: bool = True,
    softcap: float = 0.0,
    temperature: float = 1.0,
    vocab_limit: int = 0,
) -> torch.Tensor:
    """Vocab-chunked variant of :func:`fused_linear_topk_kl`."""
    if shift:
        hidden = hidden[:, :-1, :].contiguous()
        labels = labels[:, 1:].contiguous()
        topk_ids = topk_ids[:, 1:, :].contiguous()
        topk_logprobs = topk_logprobs[:, 1:, :].contiguous()
    d = hidden.shape[-1]
    k = topk_ids.shape[-1]
    return FusedLinearTopKKLVocabChunked.apply(
        hidden.reshape(-1, d),
        labels.reshape(-1),
        topk_ids.reshape(-1, k).long(),
        topk_logprobs.reshape(-1, k),
        weight_slice_fn, vocab_size, vocab_chunk, token_chunk,
        ignore_index, granularity, softcap, temperature, vocab_limit,
    )
