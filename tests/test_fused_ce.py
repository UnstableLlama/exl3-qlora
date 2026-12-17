"""
Correctness tests for the fused linear cross-entropy head.

Validates that streaming the logits over token chunks gives exactly the same
loss and hidden-state gradient as the naive
``cross_entropy(hidden @ weight, labels)`` -- and that the chunk size does not
change the result. Runs on CPU; needs only torch.

Run:  python tests/test_fused_ce.py
"""

from __future__ import annotations
import os
import sys
import types
import importlib.util
import weakref
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TRAIN_DIR = os.path.join(_ROOT, "exllamav3", "training")

_pkg = types.ModuleType("exl3train")
_pkg.__path__ = [_TRAIN_DIR]
sys.modules["exl3train"] = _pkg


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"exl3train.{name}", os.path.join(_TRAIN_DIR, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[f"exl3train.{name}"] = m
    spec.loader.exec_module(m)
    return m


_fce = _load("fused_ce")
FusedLinearCrossEntropy = _fce.FusedLinearCrossEntropy
FusedLinearCrossEntropyVocabChunked = _fce.FusedLinearCrossEntropyVocabChunked
TrainableHeadCrossEntropy = _fce.TrainableHeadCrossEntropy
fused_linear_cross_entropy = _fce.fused_linear_cross_entropy
fused_linear_cross_entropy_vocab_chunked = _fce.fused_linear_cross_entropy_vocab_chunked
trainable_head_cross_entropy = _fce.trainable_head_cross_entropy
IGNORE_INDEX = _fce.IGNORE_INDEX


def _slice_fn(weight):
    """Mock column-slice reconstructor over a dense weight (the EXL3 head provides
    the real one via get_weight_tensor_slice; granularity 1 for the dense mock)."""
    return lambda s, n: weight[:, s:s + n]


def _naive(hidden, weight, labels, ignore_index=IGNORE_INDEX):
    logits = hidden @ weight
    return F.cross_entropy(logits, labels, ignore_index=ignore_index)


def test_vocab_weight_tile_released_before_next_reconstruction():
    weight = torch.randn(8, 24, dtype=torch.float64)
    hidden = torch.randn(5, 8, dtype=torch.float64, requires_grad=True)
    labels = torch.arange(5)
    previous = None
    calls = 0

    def reconstruct(start, width):
        nonlocal previous, calls
        assert previous is None or previous() is None, "previous weight tile still live"
        tile = weight[:, start:start + width].clone()
        previous = weakref.ref(tile)
        calls += 1
        return tile

    loss = FusedLinearCrossEntropyVocabChunked.apply(
        hidden, labels, reconstruct, 24, 8, 3, IGNORE_INDEX, 1, 0.0, "mean")
    loss.backward()
    assert calls == 6  # three tiles in each of forward and backward
    assert previous() is None


def test_loss_and_grad_parity():
    torch.manual_seed(0)
    n, d, v = 40, 16, 50
    weight = torch.randn(d, v, dtype=torch.float64)
    wf = lambda: weight

    h1 = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, v, (n,))

    h2 = h1.detach().clone().requires_grad_(True)

    loss_ref = _naive(h1, weight, labels)
    loss_ref.backward()

    loss_fused = FusedLinearCrossEntropy.apply(h2, labels, wf, 7, IGNORE_INDEX, 0.0, "mean")
    loss_fused.backward()

    assert torch.allclose(loss_ref, loss_fused, atol=1e-10), \
        f"loss mismatch: {loss_ref.item()} vs {loss_fused.item()}"
    assert torch.allclose(h1.grad, h2.grad, atol=1e-9), "grad_hidden mismatch"
    print(f"[fce] loss/grad parity PASSED  (loss={loss_fused.item():.6f})")


def test_ignore_index():
    torch.manual_seed(1)
    n, d, v = 30, 12, 40
    weight = torch.randn(d, v, dtype=torch.float64)
    wf = lambda: weight
    labels = torch.randint(0, v, (n,))
    labels[::3] = IGNORE_INDEX  # mask out a third of tokens

    h1 = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)

    loss_ref = _naive(h1, weight, labels); loss_ref.backward()
    loss_fused = FusedLinearCrossEntropy.apply(h2, labels, wf, 5, IGNORE_INDEX, 0.0, "mean")
    loss_fused.backward()

    assert torch.allclose(loss_ref, loss_fused, atol=1e-10), "loss mismatch (ignore_index)"
    assert torch.allclose(h1.grad, h2.grad, atol=1e-9), "grad mismatch (ignore_index)"
    # Ignored rows must get zero gradient.
    assert torch.allclose(h2.grad[::3], torch.zeros_like(h2.grad[::3]), atol=1e-12), \
        "ignored tokens received gradient"
    print("[fce] ignore_index PASSED")


def test_chunk_invariance():
    torch.manual_seed(2)
    n, d, v = 64, 16, 60
    weight = torch.randn(d, v, dtype=torch.float64)
    wf = lambda: weight
    labels = torch.randint(0, v, (n,))

    results = []
    for chunk in (1, 7, 64, 1000):
        h = torch.randn(n, d, dtype=torch.float64, generator=torch.Generator().manual_seed(9),
                        requires_grad=True)
        loss = FusedLinearCrossEntropy.apply(h, labels, wf, chunk, IGNORE_INDEX, 0.0, "mean")
        loss.backward()
        results.append((loss.detach().clone(), h.grad.clone()))

    l0, g0 = results[0]
    for li, gi in results[1:]:
        assert torch.allclose(l0, li, atol=1e-10), "loss varies with chunk size"
        assert torch.allclose(g0, gi, atol=1e-10), "grad varies with chunk size"
    print("[fce] chunk invariance PASSED")


def test_gradcheck():
    torch.manual_seed(3)
    n, d, v = 12, 8, 20
    weight = torch.randn(d, v, dtype=torch.float64)
    wf = lambda: weight
    labels = torch.randint(0, v, (n,))
    h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda h_: FusedLinearCrossEntropy.apply(h_, labels, wf, 5, IGNORE_INDEX, 0.0, "mean"),
        (h,), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok
    print("[fce] gradcheck PASSED")


def test_convenience_shift():
    """fused_linear_cross_entropy with shift must match a manual shifted CE."""
    torch.manual_seed(4)
    b, t, d, v = 2, 9, 16, 30
    weight = torch.randn(d, v, dtype=torch.float64)
    wf = lambda: weight
    hidden = torch.randn(b, t, d, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, v, (b, t))

    h2 = hidden.detach().clone().requires_grad_(True)
    # Reference: shift then flat CE.
    logits = (h2[:, :-1] @ weight).reshape(-1, v)
    tgt = labels[:, 1:].reshape(-1)
    loss_ref = F.cross_entropy(logits, tgt); loss_ref.backward()

    loss_fused = fused_linear_cross_entropy(hidden, wf, labels, chunk=4)
    loss_fused.backward()

    assert torch.allclose(loss_ref, loss_fused, atol=1e-10), "shifted loss mismatch"
    assert torch.allclose(hidden.grad, h2.grad, atol=1e-9), "shifted grad mismatch"
    print("[fce] convenience shift PASSED")


def test_vocab_chunked_parity():
    """Vocab-chunked CE must match naive F.cross_entropy on loss AND grad_hidden,
    for several vocab/token chunk sizes (incl. a chunk that doesn't divide V)."""
    torch.manual_seed(5)
    n, d, v = 48, 16, 70
    weight = torch.randn(d, v, dtype=torch.float64)
    labels = torch.randint(0, v, (n,))
    labels[::5] = IGNORE_INDEX

    for vchunk in (16, 32, v, 1000):
        for tchunk in (8, n):
            h1 = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
            h2 = h1.detach().clone().requires_grad_(True)
            loss_ref = _naive(h1, weight, labels); loss_ref.backward()
            loss = FusedLinearCrossEntropyVocabChunked.apply(
                h2, labels, _slice_fn(weight), v, vchunk, tchunk, IGNORE_INDEX, 1, 0.0, "mean")
            loss.backward()
            assert torch.allclose(loss_ref, loss, atol=1e-10), \
                f"loss mismatch (vchunk={vchunk}, tchunk={tchunk})"
            assert torch.allclose(h1.grad, h2.grad, atol=1e-9), \
                f"grad mismatch (vchunk={vchunk}, tchunk={tchunk})"
    print("[fce] vocab-chunked parity vs F.cross_entropy PASSED")


def test_vocab_chunked_matches_single_shot():
    """The chunked-vocab head must give bit-for-bit the same loss/grad as the
    existing single-shot fused head (the two production code paths agree)."""
    torch.manual_seed(6)
    n, d, v = 50, 24, 64
    weight = torch.randn(d, v, dtype=torch.float64)
    labels = torch.randint(0, v, (n,)); labels[3] = IGNORE_INDEX

    h1 = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    loss_a = FusedLinearCrossEntropy.apply(h1, labels, lambda: weight, 7, IGNORE_INDEX, 0.0, "mean")
    loss_a.backward()
    loss_b = FusedLinearCrossEntropyVocabChunked.apply(
        h2, labels, _slice_fn(weight), v, 16, 7, IGNORE_INDEX, 1, 0.0, "mean")
    loss_b.backward()
    assert torch.allclose(loss_a, loss_b, atol=1e-12), "loss differs from single-shot"
    assert torch.allclose(h1.grad, h2.grad, atol=1e-11), "grad differs from single-shot"
    print("[fce] vocab-chunked == single-shot PASSED")


def test_vocab_chunked_gradcheck():
    torch.manual_seed(7)
    n, d, v = 12, 8, 23
    weight = torch.randn(d, v, dtype=torch.float64)
    labels = torch.randint(0, v, (n,))
    h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda h_: FusedLinearCrossEntropyVocabChunked.apply(
            h_, labels, _slice_fn(weight), v, 8, 5, IGNORE_INDEX, 1, 0.0, "mean"),
        (h,), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok
    print("[fce] vocab-chunked gradcheck PASSED")


def test_low_precision_weight_parity():
    # Session 11 dtype scheme: a half/bf16 head weight is no longer upcast to a
    # full fp32 [d, V] copy -- the matmul runs in the weight's dtype and only
    # the logits tile is upcast. Verify loss + grad_hidden stay within the
    # half-precision noise band of the fp32 reference, for BOTH fused heads.
    torch.manual_seed(3)
    n, d, v = 64, 32, 512
    weight32 = torch.randn(d, v, dtype=torch.float32)
    weight_bf = weight32.to(torch.bfloat16)
    hidden = torch.randn(n, d, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, v, (n,))
    labels[::7] = IGNORE_INDEX

    # fp32 reference on the SAME (bf16-rounded) weight values, so the only
    # difference under test is the matmul/softmax dtype path, not the rounding
    # of the weights themselves.
    ref_w = weight_bf.to(torch.float32)
    ref = _naive(hidden, ref_w, labels)
    ref.backward()
    g_ref, hidden.grad = hidden.grad, None

    # Relative tolerance: bf16 matmul noise scales with the logit magnitude
    # (randn weights at d=32 give large logits), so compare relatively.
    rel = lambda a, b: abs(a - b) / max(abs(b), 1e-9)

    loss = FusedLinearCrossEntropy.apply(hidden, labels, lambda: weight_bf, 16,
                                         IGNORE_INDEX, 0.0, "mean")
    loss.backward()
    g_fused, hidden.grad = hidden.grad, None
    assert rel(loss.item(), ref.item()) < 2e-3, (loss.item(), ref.item())
    cos = F.cosine_similarity(g_fused.flatten(), g_ref.flatten(), dim=0)
    assert cos > 0.999, f"grad cosine {cos}"

    loss_vc = FusedLinearCrossEntropyVocabChunked.apply(
        hidden, labels, _slice_fn(weight_bf), v, 128, 16, IGNORE_INDEX, 1, 0.0, "mean")
    loss_vc.backward()
    g_vc, hidden.grad = hidden.grad, None
    assert rel(loss_vc.item(), ref.item()) < 2e-3, (loss_vc.item(), ref.item())
    cos = F.cosine_similarity(g_vc.flatten(), g_ref.flatten(), dim=0)
    assert cos > 0.999, f"vocab-chunked grad cosine {cos}"
    # The two fused paths agree on the loss (same fp32 softmax stats over the
    # same bf16 logit values); their grads differ only by bf16 tile
    # reassociation (probs cast to bf16 against different tile shapes), which
    # measures ~0.4% of the peak grad -- bound at 1%.
    assert abs(loss.item() - loss_vc.item()) < 1e-5
    assert (g_fused - g_vc).abs().max() < 1e-2 * g_fused.abs().max()
    print("[fce] low-precision (bf16) weight parity PASSED")


def _naive_softcap(hidden, weight, labels, cap, ignore_index=IGNORE_INDEX):
    logits = hidden @ weight
    logits = cap * torch.tanh(logits / cap)
    return F.cross_entropy(logits, labels, ignore_index=ignore_index)


def test_softcap_parity():
    """Both fused heads with softcap must match the naive
    F.cross_entropy(cap * tanh((h @ W) / cap), labels) on loss AND grad_hidden
    (the Session-12 Gemma final-softcap path), across chunk sizes and with
    ignored tokens."""
    torch.manual_seed(8)
    n, d, v, cap = 48, 16, 70, 30.0
    weight = torch.randn(d, v, dtype=torch.float64) * 3   # push some logits past cap
    labels = torch.randint(0, v, (n,))
    labels[::5] = IGNORE_INDEX

    for chunk in (7, n):
        h1 = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        h3 = h1.detach().clone().requires_grad_(True)
        loss_ref = _naive_softcap(h1, weight, labels, cap); loss_ref.backward()

        loss = FusedLinearCrossEntropy.apply(h2, labels, lambda: weight, chunk,
                                             IGNORE_INDEX, cap, "mean")
        loss.backward()
        assert torch.allclose(loss_ref, loss, atol=1e-10), \
            f"softcap loss mismatch (chunk={chunk})"
        assert torch.allclose(h1.grad, h2.grad, atol=1e-9), \
            f"softcap grad mismatch (chunk={chunk})"

        loss_vc = FusedLinearCrossEntropyVocabChunked.apply(
            h3, labels, _slice_fn(weight), v, 16, chunk, IGNORE_INDEX, 1, cap, "mean")
        loss_vc.backward()
        assert torch.allclose(loss_ref, loss_vc, atol=1e-10), \
            f"softcap vocab-chunked loss mismatch (chunk={chunk})"
        assert torch.allclose(h1.grad, h3.grad, atol=1e-9), \
            f"softcap vocab-chunked grad mismatch (chunk={chunk})"
    print("[fce] softcap parity vs naive capped CE PASSED")


def test_softcap_gradcheck():
    torch.manual_seed(9)
    n, d, v, cap = 12, 8, 20, 5.0
    weight = torch.randn(d, v, dtype=torch.float64)
    labels = torch.randint(0, v, (n,))
    h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda h_: FusedLinearCrossEntropy.apply(h_, labels, lambda: weight, 5,
                                                 IGNORE_INDEX, cap, "mean"),
        (h,), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok
    ok = torch.autograd.gradcheck(
        lambda h_: FusedLinearCrossEntropyVocabChunked.apply(
            h_, labels, _slice_fn(weight), v, 8, 5, IGNORE_INDEX, 1, cap, "mean"),
        (h,), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok
    print("[fce] softcap gradcheck PASSED")


def test_fp16_large_vocab_no_underflow_mean_and_none():
    """M01 / R2-01: FP16 head weight with large V and large denom (mean) or
    tiny per-token upstream weight (none) must NOT flush non-target probs to 0."""
    torch.manual_seed(11)
    n, d, v = 2048, 16, 8192
    # At V=8192 and denom=2048, 1/(V*denom) = 5.96e-8 == FP16 smallest subnormal;
    # dividing before the fp16 cast destroys the non-target push-down gradient.
    weight_fp16 = (torch.randn(d, v, dtype=torch.float32) * 0.05).to(torch.float16)
    weight_ref = weight_fp16.float()
    hidden0 = torch.randn(n, d, dtype=torch.float32) * 0.5
    labels = torch.randint(0, v, (n,))
    labels[::11] = IGNORE_INDEX

    # (a) reduction="mean"
    h_ref = hidden0.clone().requires_grad_(True)
    loss_ref = _naive(h_ref, weight_ref, labels)
    loss_ref.backward()
    g_ref = h_ref.grad.clone()

    for name, fn in [
        ("single_shot", lambda h: FusedLinearCrossEntropy.apply(
            h, labels, lambda: weight_fp16, 256, IGNORE_INDEX, 0.0, "mean")),
        ("vocab_chunked", lambda h: FusedLinearCrossEntropyVocabChunked.apply(
            h, labels, _slice_fn(weight_fp16), v, 2048, 256, IGNORE_INDEX, 1, 0.0, "mean")),
    ]:
        h = hidden0.clone().requires_grad_(True)
        loss = fn(h)
        loss.backward()
        cos = F.cosine_similarity(h.grad.flatten(), g_ref.flatten(), dim=0).item()
        rel = (h.grad - g_ref).norm().item() / g_ref.norm().item()
        assert cos > 0.999 and rel < 2e-2, f"{name} mean fp16 underflow: cos={cos}, rel={rel}"

    # (b) reduction="none" with tiny upstream weights (1e-4, like DPO/GRPO/EBFT)
    # and a NaN upstream weight on an ignored position (must stay exact 0).
    g_out = torch.full((n,), 1e-4, dtype=torch.float32)
    g_out_safe = torch.where(labels != IGNORE_INDEX, g_out, torch.zeros_like(g_out))
    h_ref = hidden0.clone().requires_grad_(True)
    nll_ref = F.cross_entropy(h_ref @ weight_ref, labels, ignore_index=IGNORE_INDEX, reduction="none")
    (nll_ref * g_out_safe).sum().backward()
    g_ref_none = h_ref.grad.clone()

    g_out_poisoned = g_out.clone()
    g_out_poisoned[labels == IGNORE_INDEX] = float("nan")
    for name, fn in [
        ("single_shot", lambda h: FusedLinearCrossEntropy.apply(
            h, labels, lambda: weight_fp16, 256, IGNORE_INDEX, 0.0, "none")),
        ("vocab_chunked", lambda h: FusedLinearCrossEntropyVocabChunked.apply(
            h, labels, _slice_fn(weight_fp16), v, 2048, 256, IGNORE_INDEX, 1, 0.0, "none")),
    ]:
        h = hidden0.clone().requires_grad_(True)
        nll = fn(h)
        nll.backward(g_out_poisoned)
        assert torch.isfinite(h.grad).all(), f"{name} none produced nonfinite grad"
        assert (h.grad[labels == IGNORE_INDEX] == 0).all(), f"{name} ignored grad nonzero"
        cos = F.cosine_similarity(h.grad.flatten(), g_ref_none.flatten(), dim=0).item()
        rel = (h.grad - g_ref_none).norm().item() / g_ref_none.norm().item()
        assert cos > 0.999 and rel < 2e-2, f"{name} none fp16 underflow: cos={cos}, rel={rel}"
    print("[fce] fp16 large-vocab no underflow (mean & none) PASSED")


def test_label_validation_and_positive_ignore_index():
    """M04: Reject negative or >=V non-ignored labels; allow positive ignore_index >= V."""
    import pytest
    torch.manual_seed(12)
    n, d, v = 16, 8, 20
    weight = torch.randn(d, v, dtype=torch.float64)
    h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)

    # Invalid negative non-ignored label (-1 when ignore_index=-100)
    bad_neg = torch.randint(0, v, (n,))
    bad_neg[3] = -1
    with pytest.raises(IndexError):
        FusedLinearCrossEntropy.apply(h, bad_neg, lambda: weight, 5, IGNORE_INDEX, 0.0, "mean")
    with pytest.raises(IndexError):
        FusedLinearCrossEntropyVocabChunked.apply(
            h, bad_neg, _slice_fn(weight), v, 8, 5, IGNORE_INDEX, 1, 0.0, "mean")

    # Invalid >= V non-ignored label
    bad_hi = torch.randint(0, v, (n,))
    bad_hi[4] = v
    with pytest.raises(IndexError):
        FusedLinearCrossEntropy.apply(h, bad_hi, lambda: weight, 5, IGNORE_INDEX, 0.0, "mean")
    with pytest.raises(IndexError):
        FusedLinearCrossEntropyVocabChunked.apply(
            h, bad_hi, _slice_fn(weight), v, 8, 5, IGNORE_INDEX, 1, 0.0, "mean")

    # Positive ignore_index >= V must NOT go OOB and must match naive F.cross_entropy
    pos_ign = v + 7
    labels = torch.randint(0, v, (n,))
    labels[::3] = pos_ign
    h1 = h.detach().clone().requires_grad_(True)
    h2 = h.detach().clone().requires_grad_(True)
    h3 = h.detach().clone().requires_grad_(True)

    loss_ref = _naive(h1, weight, labels, ignore_index=pos_ign)
    loss_ref.backward()

    loss_s = FusedLinearCrossEntropy.apply(h2, labels, lambda: weight, 5, pos_ign, 0.0, "mean")
    loss_s.backward()
    assert torch.allclose(loss_ref, loss_s, atol=1e-10)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-9)

    loss_vc = FusedLinearCrossEntropyVocabChunked.apply(
        h3, labels, _slice_fn(weight), v, 8, 5, pos_ign, 1, 0.0, "mean")
    loss_vc.backward()
    assert torch.allclose(loss_ref, loss_vc, atol=1e-10)
    assert torch.allclose(h1.grad, h3.grad, atol=1e-9)
    print("[fce] label validation & positive ignore_index PASSED")


def test_trainable_head_ce_gradcheck_and_fp16_no_underflow():
    """M21: TrainableHeadCrossEntropy gradcheck (all surfaces + softcap) and
    large-vocab FP16 no-underflow parity."""
    torch.manual_seed(13)
    m, d, v, r = 10, 8, 24, 3
    dt = torch.float64
    targets = torch.randint(0, v, (m,))
    token_ids = torch.tensor([2, 7, 15], dtype=torch.long)

    # (a) Gradcheck with lora_head + head_token_rows + softcap
    w_frozen = torch.randn(d, v, dtype=dt)
    hs = torch.randn(m, d, dtype=dt, requires_grad=True)
    ha = torch.randn(d, r, dtype=dt, requires_grad=True)
    hb = torch.randn(r, v, dtype=dt, requires_grad=True)
    htr = torch.randn(len(token_ids), d, dtype=dt, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda hs_, ha_, hb_, htr_: trainable_head_cross_entropy(
            hs_, targets, w_frozen, train_head=False,
            head_lora_a=ha_, head_lora_b=hb_, lora_scale=0.5,
            head_token_rows=htr_, token_ids=token_ids, chunk=4, softcap=5.0,
        ),
        (hs, ha, hb, htr), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok

    # (b) Gradcheck with train_head + head_token_rows
    w_train = torch.randn(d, v, dtype=dt, requires_grad=True)
    hs2 = torch.randn(m, d, dtype=dt, requires_grad=True)
    htr2 = torch.randn(len(token_ids), d, dtype=dt, requires_grad=True)
    ok = torch.autograd.gradcheck(
        lambda hs_, w_, htr_: trainable_head_cross_entropy(
            hs_, targets, w_, train_head=True,
            head_token_rows=htr_, token_ids=token_ids, chunk=3, softcap=0.0,
        ),
        (hs2, w_train, htr2), eps=1e-6, atol=1e-6, rtol=1e-4,
    )
    assert ok

    # (c) Large-vocab FP16 frozen head with lora_head + head_token_rows: no underflow
    m_big, d_big, v_big, r_big = 1024, 16, 8192, 4
    w_fp16 = (torch.randn(d_big, v_big, dtype=torch.float32) * 0.05).to(torch.float16)
    hs0 = torch.randn(m_big, d_big, dtype=torch.float32) * 0.5
    ha0 = torch.randn(d_big, r_big, dtype=torch.float32) * 0.1
    hb0 = torch.randn(r_big, v_big, dtype=torch.float32) * 0.1
    tids = torch.tensor([5, 100, 4096], dtype=torch.long)
    htr0 = torch.randn(len(tids), d_big, dtype=torch.float32) * 0.1
    tgts = torch.randint(0, v_big, (m_big,))

    # FP32 reference
    hs_r = hs0.clone().requires_grad_(True)
    ha_r = ha0.clone().requires_grad_(True)
    hb_r = hb0.clone().requires_grad_(True)
    htr_r = htr0.clone().requires_grad_(True)
    logits_r = hs_r @ w_fp16.float() + 0.5 * ((hs_r @ ha_r) @ hb_r)
    logits_r = logits_r.index_copy(1, tids, hs_r @ htr_r.t())
    loss_r = F.cross_entropy(logits_r, tgts)
    loss_r.backward()

    # TrainableHeadCrossEntropy with FP16 w_fp16
    hs_c = hs0.clone().requires_grad_(True)
    ha_c = ha0.clone().requires_grad_(True)
    hb_c = hb0.clone().requires_grad_(True)
    htr_c = htr0.clone().requires_grad_(True)
    loss_c = trainable_head_cross_entropy(
        hs_c, tgts, w_fp16, train_head=False,
        head_lora_a=ha_c, head_lora_b=hb_c, lora_scale=0.5,
        head_token_rows=htr_c, token_ids=tids, chunk=256, softcap=0.0,
    )
    loss_c.backward()

    assert abs(loss_c.item() - loss_r.item()) < 5e-3
    for name, gc, gr in [
        ("hs", hs_c.grad, hs_r.grad),
        ("ha", ha_c.grad, ha_r.grad),
        ("hb", hb_c.grad, hb_r.grad),
        ("htr", htr_c.grad, htr_r.grad),
    ]:
        cos = F.cosine_similarity(gc.flatten(), gr.flatten(), dim=0).item()
        assert cos > 0.999, f"M21 {name} grad underflow: cos={cos}"
    print("[fce] TrainableHeadCrossEntropy gradcheck & fp16 no-underflow PASSED")


def test_temperature_and_logical_vocab_limit():
    """M03 & R2-11: temperature scaling + logical vocab_limit masking match
    naive CE over the unpadded vocab slice (including with softcap)."""
    torch.manual_seed(14)
    n, d, v_real, v_pad = 12, 8, 17, 24
    temp, cap = 0.6, 5.0
    w = torch.randn(d, v_pad, dtype=torch.float64)
    # Huge garbage weights in padded columns must contribute 0 prob and 0 grad.
    w[:, v_real:] = 100.0
    h0 = torch.randn(n, d, dtype=torch.float64)
    labels = torch.randint(0, v_real, (n,))
    labels[::4] = IGNORE_INDEX
    g_out = torch.rand(n, dtype=torch.float64)

    # Naive reference over [:v_real] only
    hr = h0.clone().requires_grad_(True)
    logits_r = cap * torch.tanh((hr @ w[:, :v_real]) / cap) / temp
    nll_r = F.cross_entropy(logits_r, labels, ignore_index=IGNORE_INDEX, reduction="none")
    (nll_r * g_out).sum().backward()

    for name, fn in [
        ("single", lambda h: FusedLinearCrossEntropy.apply(
            h, labels, lambda: w, 5, IGNORE_INDEX, cap, "none", temp, v_real)),
        ("vocab_chunked", lambda h: FusedLinearCrossEntropyVocabChunked.apply(
            h, labels, _slice_fn(w), v_pad, 8, 5, IGNORE_INDEX, 1, cap, "none", temp, v_real)),
    ]:
        h = h0.clone().requires_grad_(True)
        nll = fn(h)
        nll.backward(g_out)
        assert torch.allclose(nll, nll_r, atol=1e-9), f"{name} nll mismatch"
        assert torch.allclose(h.grad, hr.grad, atol=1e-8), f"{name} grad mismatch"

    # TrainableHeadCrossEntropy with vocab_limit
    valid = labels != IGNORE_INDEX
    hr2 = h0[valid].clone().requires_grad_(True)
    loss_r2 = F.cross_entropy(cap * torch.tanh((hr2 @ w[:, :v_real]) / cap), labels[valid])
    loss_r2.backward()
    ht = h0[valid].clone().requires_grad_(True)
    loss_t = trainable_head_cross_entropy(
        ht, labels[valid], w, train_head=False, chunk=4, softcap=cap, vocab_limit=v_real)
    loss_t.backward()
    assert torch.allclose(loss_t, loss_r2, atol=1e-9)
    assert torch.allclose(ht.grad, hr2.grad, atol=1e-8)
    print("[fce] temperature & logical vocab_limit PASSED")


def main():
    from util import run_timed
    run_timed([
        test_vocab_weight_tile_released_before_next_reconstruction,
        test_loss_and_grad_parity,
        test_ignore_index,
        test_chunk_invariance,
        test_gradcheck,
        test_convenience_shift,
        test_vocab_chunked_parity,
        test_vocab_chunked_matches_single_shot,
        test_vocab_chunked_gradcheck,
        test_low_precision_weight_parity,
        test_softcap_parity,
        test_softcap_gradcheck,
        test_fp16_large_vocab_no_underflow_mean_and_none,
        test_label_validation_and_positive_ignore_index,
        test_trainable_head_ce_gradcheck_and_fp16_no_underflow,
    ], label="fused-CE")
    print("\nAll fused cross-entropy checks passed.")


if __name__ == "__main__":
    main()
