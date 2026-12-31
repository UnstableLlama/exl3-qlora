"""
CUDA Triton forward + backward parity tests for NemoChonk's differentiable
``DSAIndexer`` gathered-KV sparse attention (``exllamav3.training.dsa_sparse``).

Verifies that:
  1. Forward output matches the pure-torch gathered reference in fp32, bf16,
     and fp16 (both MQA ``nq=32, nkv=1`` and non-multiple-of-16 GQA groups).
  2. Backward gradients ``(dq, dk, dv)`` match autograd through the reference
     in fp32 (tight tolerance) and bf16/fp16 (half-precision tolerance).
  3. All-masked (``-1``) rows produce finite zero outputs and zero gradients.
"""

import pytest
import torch

from exllamav3.training import dsa_sparse


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype,atol_fwd,atol_bwd", [
    (torch.float32, 1e-4, 2e-4),
    (torch.bfloat16, 2e-2, 5e-2),
    (torch.float16, 5e-3, 2e-2),
])
@pytest.mark.parametrize("bsz,seq,nq,nkv,hd,budget", [
    (1, 96, 32, 1, 128, 48),     # NemoChonk MQA shape (group=32, >budget)
    (2, 64, 6, 2, 64, 32),       # Non-multiple-of-16 GQA group (group=3)
])
def test_dsa_sparse_triton_fwd_bwd_parity(dtype, atol_fwd, atol_bwd, bsz, seq, nq, nkv, hd, budget):
    torch.manual_seed(42)
    dev = torch.device("cuda")
    sm_scale = hd ** -0.5

    q_idx = torch.randn(bsz, seq, 4, 32, device=dev)
    w_idx = torch.randn(bsz, seq, 4, device=dev)
    k_idx = torch.randn(bsz, seq, 32, device=dev)
    indices = dsa_sparse.select_dsa_indices_ref(
        q_idx, w_idx, k_idx, token_budget=budget, weight_scale=(4 * 32) ** -0.5
    )

    q0 = torch.randn(bsz, seq, nq, hd, device=dev, dtype=dtype)
    k0 = torch.randn(bsz, seq, nkv, hd, device=dev, dtype=dtype)
    v0 = torch.randn(bsz, seq, nkv, hd, device=dev, dtype=dtype)
    go = torch.randn(bsz, seq, nq, hd, device=dev, dtype=dtype)

    # Triton path
    qt = q0.detach().clone().requires_grad_(True)
    kt = k0.detach().clone().requires_grad_(True)
    vt = v0.detach().clone().requires_grad_(True)
    ot = dsa_sparse.dsa_sparse_attend(qt, kt, vt, indices, sm_scale)
    ot.backward(go)

    # Reference path (in fp32 for ground truth, cast inputs from dtype)
    qr = q0.detach().float().clone().requires_grad_(True)
    kr = k0.detach().float().clone().requires_grad_(True)
    vr = v0.detach().float().clone().requires_grad_(True)
    R = bsz * seq
    or_ = dsa_sparse.dsa_sparse_attend_reference(
        qr.view(R, nq, hd), kr.view(R, nkv, hd), vr.view(R, nkv, hd),
        indices, sm_scale,
    ).view(bsz, seq, nq, hd)
    or_.backward(go.float())

    assert torch.allclose(ot.float(), or_.float(), atol=atol_fwd, rtol=atol_fwd), (
        f"fwd max diff: {(ot.float() - or_.float()).abs().max().item()}"
    )
    assert torch.allclose(qt.grad.float(), qr.grad.float(), atol=atol_bwd, rtol=atol_bwd), (
        f"dq max diff: {(qt.grad.float() - qr.grad.float()).abs().max().item()}"
    )
    assert torch.allclose(kt.grad.float(), kr.grad.float(), atol=atol_bwd, rtol=atol_bwd), (
        f"dk max diff: {(kt.grad.float() - kr.grad.float()).abs().max().item()}"
    )
    assert torch.allclose(vt.grad.float(), vr.grad.float(), atol=atol_bwd, rtol=atol_bwd), (
        f"dv max diff: {(vt.grad.float() - vr.grad.float()).abs().max().item()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dsa_sparse_triton_all_masked_row_no_nan():
    dev = torch.device("cuda")
    q = torch.randn(1, 8, 16, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 8, 1, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 8, 1, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.full((8, 32), -1, dtype=torch.int32, device=dev)
    indices[1:, 0] = 0

    o = dsa_sparse.dsa_sparse_attend(q, k, v, indices, 64 ** -0.5)
    assert torch.isfinite(o).all()
    assert (o[:, 0] == 0).all()
    o.sum().backward()
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()
    assert torch.isfinite(v.grad).all()
    assert (q.grad[:, 0] == 0).all()
