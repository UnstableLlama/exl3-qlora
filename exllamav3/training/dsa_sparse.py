"""
Differentiable gathered-KV sparse attention for NemoChonk's token-level NoPE
``DSAIndexer`` (``exllamav3/modules/qsa_indexer.py``).

Why this exists
---------------
NemoChonk's ``sparse_mqa`` layers run a frozen Lightning Indexer
(``DSAIndexer``) that selects up to ``token_budget`` (2048) causal keys per
query token. At ``seq_len <= token_budget``, every causal key fits in the
budget and dense attention is exact. Past ``token_budget``, inference attends
only to the selected keys; training must do the same so long-context runs
(>2k) stay aligned with inference and stay ``O(T * token_budget)`` in memory
and compute rather than ``O(T^2)``.

Design
------
* The indexer itself stays frozen (``torch.no_grad()``): no gradient flows
  through discrete top-k selection, matching QLoRA's frozen-base contract.
* ``select_dsa_indices`` calls the loaded ``DSAIndexer.project`` and
  ``DSAIndexer._select_row_indices`` (the exact Triton/CUDA scoring and
  ``dsa_topk`` kernels inference uses), returning flat ``[B * T, K_pad]``
  ``int32`` key indices (``-1`` padded).
* ``dsa_sparse_attend`` computes differentiable gathered GQA/MQA attention
  over ``(q, k, v, indices)``:
    - On CUDA (``fp16`` / ``bf16`` / ``fp32``, power-of-two ``head_dim``):
      a Triton Flash-style forward kernel (storing ``lse``) and fused backward
      kernel (computing ``dq`` in registers and accumulating ``dk`` / ``dv``
      in fp32 via ``tl.atomic_add``). Memory is ``O(T * K_pad)`` for indices
      and ``O(T * H)`` for ``lse``.
    - On CPU / ``fp64`` / non-power-of-two ``head_dim``: a chunked pure-torch
      gathered reference, autograd-capable and ``gradcheck``-compatible.
"""

from __future__ import annotations
from typing import Optional
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no-triton environments
    triton = None
    tl = None
    _HAS_TRITON = False


_LOG2E = 1.4426950408889634


if _HAS_TRITON:
    @triton.jit(do_not_specialize=["R", "K_pad"])
    def _dsa_sparse_fwd_kernel(
        Q, K, V, Indices, O, LSE,
        R, K_pad,
        stride_qr: tl.constexpr, stride_qh: tl.constexpr,
        stride_kr: tl.constexpr, stride_kh: tl.constexpr,
        stride_vr: tl.constexpr, stride_vh: tl.constexpr,
        stride_or: tl.constexpr, stride_oh: tl.constexpr,
        stride_lr: tl.constexpr,
        group: tl.constexpr,
        head_dim: tl.constexpr,
        scale_log2e: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        kvh = tl.program_id(1).to(tl.int64)
        hb = tl.program_id(2).to(tl.int64)

        h_off = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_off < group
        q_heads = kvh * group + h_off
        offs_d = tl.arange(0, head_dim)
        offs_n = tl.arange(0, BLOCK_N)

        q_ptrs = Q + r * stride_qr + q_heads[:, None] * stride_qh + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, head_dim), dtype=tl.float32)

        idx_base = Indices + r * K_pad
        k_head_base = K + kvh * stride_kh
        v_head_base = V + kvh * stride_vh

        for n0 in range(0, K_pad, BLOCK_N):
            n_ok = (n0 + offs_n) < K_pad
            idx = tl.load(idx_base + n0 + offs_n, mask=n_ok, other=-1)
            valid = n_ok & (idx >= 0)
            safe_idx = tl.where(valid, idx, 0).to(tl.int64)

            k_tile = tl.load(
                k_head_base + safe_idx[:, None] * stride_kr + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_head_base + safe_idx[:, None] * stride_vr + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )

            if IS_FP32:
                scores = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")
            else:
                scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
            scores = scores * scale_log2e
            scores = tl.where(valid[None, :], scores, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.where(valid[None, :], tl.exp2(scores - m_exp[:, None]), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp2(m_i - m_exp))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            if IS_FP32:
                acc = tl.dot(p, v_tile, acc, input_precision="ieee")
            else:
                acc = tl.dot(p.to(q_tile.dtype), v_tile, acc, out_dtype=tl.float32)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o_tile = acc * inv_l[:, None]
        o_ptrs = O + r * stride_or + q_heads[:, None] * stride_oh + offs_d[None, :]
        tl.store(o_ptrs, o_tile.to(q_tile.dtype), mask=h_mask[:, None])

        lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), 0.0)
        tl.store(LSE + r * stride_lr + q_heads, lse, mask=h_mask)


    @triton.jit(do_not_specialize=["R", "K_pad"])
    def _dsa_sparse_bwd_kernel(
        Q, K, V, dO, LSE, D_buf, Indices,
        dQ, dK, dV,
        R, K_pad,
        stride_qr: tl.constexpr, stride_qh: tl.constexpr,
        stride_kr: tl.constexpr, stride_kh: tl.constexpr,
        stride_vr: tl.constexpr, stride_vh: tl.constexpr,
        stride_lr: tl.constexpr,
        group: tl.constexpr,
        head_dim: tl.constexpr,
        scale: tl.constexpr,
        scale_log2e: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        kvh = tl.program_id(1).to(tl.int64)
        hb = tl.program_id(2).to(tl.int64)

        h_off = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_off < group
        q_heads = kvh * group + h_off
        offs_d = tl.arange(0, head_dim)
        offs_n = tl.arange(0, BLOCK_N)

        q_ptrs = Q + r * stride_qr + q_heads[:, None] * stride_qh + offs_d[None, :]
        do_ptrs = dO + r * stride_qr + q_heads[:, None] * stride_qh + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)
        do_tile = tl.load(do_ptrs, mask=h_mask[:, None], other=0.0)
        lse_tile = tl.load(LSE + r * stride_lr + q_heads, mask=h_mask, other=0.0)
        d_tile = tl.load(D_buf + r * stride_lr + q_heads, mask=h_mask, other=0.0)

        dq_acc = tl.zeros((BLOCK_H, head_dim), dtype=tl.float32)

        idx_base = Indices + r * K_pad
        k_head_base = K + kvh * stride_kh
        v_head_base = V + kvh * stride_vh
        dk_head_base = dK + kvh * stride_kh
        dv_head_base = dV + kvh * stride_vh

        for n0 in range(0, K_pad, BLOCK_N):
            n_ok = (n0 + offs_n) < K_pad
            idx = tl.load(idx_base + n0 + offs_n, mask=n_ok, other=-1)
            valid = n_ok & (idx >= 0)
            safe_idx = tl.where(valid, idx, 0).to(tl.int64)

            k_tile = tl.load(
                k_head_base + safe_idx[:, None] * stride_kr + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_head_base + safe_idx[:, None] * stride_vr + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )

            if IS_FP32:
                scores = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")
                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision="ieee")
            else:
                scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
                dp = tl.dot(do_tile, tl.trans(v_tile), out_dtype=tl.float32)

            p = tl.where(
                h_mask[:, None] & valid[None, :],
                tl.exp2(scores * scale_log2e - lse_tile[:, None]),
                0.0,
            )
            ds = p * (dp - d_tile[:, None]) * scale

            if IS_FP32:
                dq_acc = tl.dot(ds, k_tile, dq_acc, input_precision="ieee")
                dk_tile = tl.dot(tl.trans(ds), q_tile, input_precision="ieee")
                dv_tile = tl.dot(tl.trans(p), do_tile, input_precision="ieee")
            else:
                ds_cast = ds.to(q_tile.dtype)
                p_cast = p.to(do_tile.dtype)
                dq_acc = tl.dot(ds_cast, k_tile, dq_acc, out_dtype=tl.float32)
                dk_tile = tl.dot(tl.trans(ds_cast), q_tile, out_dtype=tl.float32)
                dv_tile = tl.dot(tl.trans(p_cast), do_tile, out_dtype=tl.float32)

            tl.atomic_add(
                dk_head_base + safe_idx[:, None] * stride_kr + offs_d[None, :],
                dk_tile,
                mask=valid[:, None],
            )
            tl.atomic_add(
                dv_head_base + safe_idx[:, None] * stride_vr + offs_d[None, :],
                dv_tile,
                mask=valid[:, None],
            )

        dq_ptrs = dQ + r * stride_qr + q_heads[:, None] * stride_qh + offs_d[None, :]
        tl.store(dq_ptrs, dq_acc.to(q_tile.dtype), mask=h_mask[:, None])


def _triton_eligible(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    if not _HAS_TRITON or not q.is_cuda:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    hd = q.shape[-1]
    return hd in (32, 64, 128, 256) and k.shape[-1] == hd and v.shape[-1] == hd


class _DSASparseAttnTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                indices: torch.Tensor, sm_scale: float) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        indices = indices.contiguous()

        R, nq, hd = q.shape
        nkv = k.shape[1]
        K_pad = indices.shape[1]
        group = nq // nkv
        BLOCK_H = 16
        BLOCK_N = 32
        h_blocks = triton.cdiv(group, BLOCK_H)
        is_fp32 = q.dtype == torch.float32

        o = torch.empty_like(q)
        lse = torch.empty((R, nq), dtype=torch.float32, device=q.device)

        with torch.cuda.device(q.device):
            _dsa_sparse_fwd_kernel[(R, nkv, h_blocks)](
                q, k, v, indices, o, lse,
                R, K_pad,
                nq * hd, hd,
                nkv * hd, hd,
                nkv * hd, hd,
                nq * hd, hd,
                nq,
                group=group,
                head_dim=hd,
                scale_log2e=float(sm_scale) * _LOG2E,
                BLOCK_H=BLOCK_H,
                BLOCK_N=BLOCK_N,
                IS_FP32=is_fp32,
                num_warps=4,
                num_stages=2,
            )

        ctx.save_for_backward(q, k, v, o, lse, indices)
        ctx.sm_scale = float(sm_scale)
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        if not any(ctx.needs_input_grad[:3]):
            return None, None, None, None, None

        q, k, v, o, lse, indices = ctx.saved_tensors
        do = do.contiguous().to(q.dtype)
        R, nq, hd = q.shape
        nkv = k.shape[1]
        K_pad = indices.shape[1]
        group = nq // nkv
        BLOCK_H = 16
        BLOCK_N = 32
        h_blocks = triton.cdiv(group, BLOCK_H)
        is_fp32 = q.dtype == torch.float32

        # D[r, h] = sum_d (do[r, h, d] * o[r, h, d]) in fp32
        d_buf = (do.float() * o.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q)
        dk_f32 = torch.zeros((R, nkv, hd), dtype=torch.float32, device=q.device)
        dv_f32 = torch.zeros((R, nkv, hd), dtype=torch.float32, device=q.device)

        with torch.cuda.device(q.device):
            _dsa_sparse_bwd_kernel[(R, nkv, h_blocks)](
                q, k, v, do, lse, d_buf, indices,
                dq, dk_f32, dv_f32,
                R, K_pad,
                nq * hd, hd,
                nkv * hd, hd,
                nkv * hd, hd,
                nq,
                group=group,
                head_dim=hd,
                scale=ctx.sm_scale,
                scale_log2e=ctx.sm_scale * _LOG2E,
                BLOCK_H=BLOCK_H,
                BLOCK_N=BLOCK_N,
                IS_FP32=is_fp32,
                num_warps=4,
                num_stages=2,
            )

        grad_q = dq if ctx.needs_input_grad[0] else None
        grad_k = dk_f32.to(k.dtype) if ctx.needs_input_grad[1] else None
        grad_v = dv_f32.to(v.dtype) if ctx.needs_input_grad[2] else None
        return grad_q, grad_k, grad_v, None, None


def dsa_sparse_attend_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Chunked pure-torch gathered GQA/MQA attention (autograd-capable,
    supports fp64 ``gradcheck``).

    Args:
        q: ``[R, nq, hd]``
        k: ``[R, nkv, hd]``
        v: ``[R, nkv, hd]``
        indices: ``[R, K_pad]`` int32/int64 flat row indices into ``k``/``v``,
            ``-1`` padded.
        sm_scale: softmax scale (``1 / sqrt(hd)``).
    Returns:
        ``[R, nq, hd]`` in ``q.dtype``.
    """
    R, nq, hd = q.shape
    nkv = k.shape[1]
    rep = nq // nkv
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32

    outs = []
    for r0 in range(0, R, q_chunk):
        r1 = min(r0 + q_chunk, R)
        idx = indices[r0:r1]                            # [C, K]
        valid = idx >= 0                                # [C, K]
        safe = idx.clamp(min=0).long()                  # [C, K]

        kc = k[safe].to(acc_dt)                         # [C, K, nkv, hd]
        vc = v[safe].to(acc_dt)                         # [C, K, nkv, hd]
        if rep > 1:
            kc = kc.repeat_interleave(rep, dim=2)
            vc = vc.repeat_interleave(rep, dim=2)
        qc = q[r0:r1].to(acc_dt)                        # [C, nq, hd]

        scores = torch.einsum("chd,ckhd->chk", qc, kc) * float(sm_scale)
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        has_any = valid.any(dim=-1, keepdim=True).unsqueeze(1)
        # Replace all-(-inf) rows with 0 before softmax so backward never sees NaN.
        safe_scores = torch.where(has_any, scores, torch.zeros_like(scores))
        probs = torch.where(has_any, torch.softmax(safe_scores, dim=-1), torch.zeros_like(scores))
        oc = torch.einsum("chk,ckhd->chd", probs, vc).to(q.dtype)
        outs.append(oc)

    return torch.cat(outs, dim=0)


def dsa_sparse_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """Differentiable gathered GQA/MQA attention over ``[B, T, ...]`` inputs.

    Dispatches to the Triton ``O(T * K_pad)`` kernel on CUDA and falls back to
    :func:`dsa_sparse_attend_reference` on CPU / ``fp64`` / non-power-of-2
    head dims.
    """
    bsz, t, nq, hd = q.shape
    nkv = k.shape[2]
    qf = q.reshape(bsz * t, nq, hd)
    kf = k.reshape(bsz * t, nkv, hd)
    vf = v.reshape(bsz * t, nkv, hd)
    if _triton_eligible(qf, kf, vf):
        of = _DSASparseAttnTriton.apply(qf, kf, vf, indices, float(sm_scale))
    else:
        of = dsa_sparse_attend_reference(qf, kf, vf, indices, float(sm_scale))
    return of.view(bsz, t, nq, hd)


@torch.no_grad()
def select_dsa_indices(dsa_indexer, normed: torch.Tensor) -> torch.Tensor:
    """Run the frozen ``DSAIndexer`` on ``normed`` (``[B, T, hidden]``) and
    return flat row indices ``[B * T, K_pad]`` ``int32`` (``-1`` padded).

    Uses the exact same projection, Triton scoring kernel, and ``dsa_topk``
    kernel as ``DSAIndexer.sparse_attend_nc`` on CUDA (and an equivalent pure
    torch path on CPU for unit tests).
    """
    bsz, seq = normed.shape[:2]
    dev = normed.device
    k_pad = -(-min(int(dsa_indexer.token_budget), seq) // 32) * 32

    if dev.type == "cuda":
        with torch.cuda.device(dev):
            x_in = normed.detach().to(torch.half).contiguous()
            (q_idx, w_idx), k_idx = dsa_indexer.project(x_in, None, {})
            indices = torch.empty((bsz, seq, k_pad), dtype=torch.int32, device=dev)
            for b in range(bsz):
                idx_b = dsa_indexer._select_row_indices(
                    q_idx[b], w_idx[b], k_idx[b].contiguous(), 0, seq, None, k_pad,
                )
                if b > 0:
                    idx_b = torch.where(idx_b >= 0, idx_b + b * seq, -1)
                indices[b] = idx_b
        return indices.view(bsz * seq, k_pad)

    # Pure-torch CPU fallback (unit tests / no-GPU environments)
    x_in = normed.detach().to(torch.float32)
    (q_idx, w_idx), k_idx = dsa_indexer.project(x_in, None, {})
    return select_dsa_indices_ref(
        q_idx, w_idx, k_idx,
        token_budget=int(dsa_indexer.token_budget),
        weight_scale=float(dsa_indexer.weight_scale),
    )


@torch.no_grad()
def select_dsa_indices_ref(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_idx: torch.Tensor,
    token_budget: int,
    weight_scale: float,
) -> torch.Tensor:
    """Pure-torch reference for ``DSAIndexer`` top-k causal selection.

    Args:
        q_idx: ``[B, T, H_i, D_i]``
        w_idx: ``[B, T, H_i]``
        k_idx: ``[B, T, D_i]``
    Returns:
        ``[B * T, K_pad]`` ``int32`` flat row indices, ``-1`` padded.
    """
    bsz, seq = q_idx.shape[:2]
    dev = q_idx.device
    k_sel = min(int(token_budget), seq)
    k_pad = -(-k_sel // 32) * 32
    out = torch.full((bsz, seq, k_pad), -1, dtype=torch.int32, device=dev)

    q_f = q_idx.float()
    w_f = w_idx.float()
    k_f = k_idx.float()
    q_pos = torch.arange(seq, device=dev)[:, None]
    k_pos = torch.arange(seq, device=dev)[None, :]
    causal = k_pos <= q_pos

    for b in range(bsz):
        # score[r, s] = sum_h w_idx[r, h] * relu(q_idx[r, h] . k_idx[s]) * weight_scale
        dots = torch.einsum("rhd,sd->rhs", q_f[b], k_f[b])
        scores = (torch.relu(dots) * w_f[b].unsqueeze(-1)).sum(dim=1) * weight_scale
        scores = scores.masked_fill(~causal, float("-inf"))
        top = scores.topk(k_sel, dim=-1)
        valid = top.values > float("-inf")
        idx_b = torch.where(valid, top.indices.to(torch.int32) + b * seq, -1)
        out[b, :, :k_sel] = idx_b
    return out.view(bsz * seq, k_pad)
