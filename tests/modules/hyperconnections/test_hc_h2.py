"""
H=2 HyperConnection (SenseNova Loop mHC) parity against exact fp32 reference:
- Log-space Sinkhorn (hc_eps == 0.0) and non-transposed combine matrix (transpose_comb == False)
- Fixed-identity mode (comb == False)
- Decode fold path (R <= 32: deferred hc_apply + fused RMSNorm) vs prefill path (R > 32)
- TransformerBlock hc_enter / hc_leave boundary stream expansion and mean collapse
"""

import pytest
import torch
import torch.nn.functional as F

from exllamav3.modules.hyperconnections import HyperConnection, hc_flush
from exllamav3.modules.rmsnorm import RMSNorm
from exllamav3.modules.transformer import TransformerBlock


def _ref_sinkhorn_log(logits: torch.Tensor, iters: int) -> torch.Tensor:
    z = logits
    for _ in range(iters):
        z = z - torch.logsumexp(z, dim = -1, keepdim = True)
        z = z - torch.logsumexp(z, dim = -2, keepdim = True)
    return torch.exp(z)


def _ref_mhc_step(streams, fn, base, H, iters, rms_eps, comb = True, pre_scale = 1.0):
    """Exact fp32 SenseNova MHCRouter reference for one sublayer site."""
    b, s, _, D = streams.shape
    flat = streams.float().flatten(2)
    inv = torch.rsqrt(flat.square().mean(dim = -1, keepdim = True) + rms_eps)
    mix = F.linear(flat * inv, fn.float()) + base.float()
    pre = torch.sigmoid(mix[..., :H])
    post = 2.0 * torch.sigmoid(mix[..., H:2 * H])
    collapsed = torch.matmul(pre.unsqueeze(-2), streams.float()).squeeze(-2) * pre_scale
    if comb:
        comb_m = _ref_sinkhorn_log(mix[..., 2 * H:].view(b, s, H, H), iters)
    else:
        comb_m = None
    return post, comb_m, collapsed


def _ref_apply(streams, y, post, comb):
    out = torch.matmul(comb, streams.float()) if comb is not None else streams.float()
    return out + post.unsqueeze(-1) * y.float().unsqueeze(-2)


def _make_hc(device, H, D, iters, comb = True, pre_scale = 1.0, seed = 0):
    gen = torch.Generator().manual_seed(seed)
    M = 2 * H + (H * H if comb else 0)
    hc = HyperConnection(
        config = None,
        key = "test.mhc",
        hc_mult = H,
        hidden_size = D,
        sinkhorn_iters = iters,
        hc_eps = 0.0,
        rms_norm_eps = 1e-6,
        comb = comb,
        key_fn_suffix = ".weight",
        key_base_suffix = ".bias",
        key_scale_suffix = None,
        transpose_comb = False,
        pre_scale = pre_scale,
    )
    hc.device = device
    hc.fn = (torch.randn((M, H * D), generator = gen) * 0.02).float().to(device)
    hc.base = (torch.randn((M,), generator = gen) * 0.5).float().to(device)
    hc.scale = torch.ones((3 if comb else 2,), dtype = torch.float, device = device)
    return hc


def _make_norm(device, D, seed = 100):
    gen = torch.Generator().manual_seed(seed)
    norm = RMSNorm(config = None, key = "test.norm", rms_norm_eps = 1e-6)
    norm.device = device
    norm.weight = (torch.randn((D,), generator = gen) * 0.1 + 1.0).half().to(device)
    return norm


@pytest.mark.parametrize("R", [1, 4, 32, 64])
@pytest.mark.parametrize("comb", [True, False])
def test_h2_mix_and_apply_parity(device, R, comb):
    H, D, iters = 2, 256, 20
    gen = torch.Generator().manual_seed(R * 17 + int(comb))
    streams = (torch.randn((1, R, H, D), generator = gen) * 0.7).float().to(device)
    sub_out = (torch.randn((1, R, D), generator = gen) * 0.4).half().to(device)
    hc = _make_hc(device, H, D, iters, comb = comb, seed = R * 31 + 1)

    post_ref, comb_ref, coll_ref = _ref_mhc_step(streams, hc.fn, hc.base, H, iters, 1e-6, comb = comb)
    out_ref = _ref_apply(streams, sub_out, post_ref, comb_ref)

    params = {}
    streams_test = streams.clone()
    post, comb_m, coll = hc.mix(streams_test, params)
    hc.apply_(streams_test, sub_out, post, comb_m, params)
    hc_flush(params)

    # R <= 32 uses fp16 fn_h in the decode kernel; R > 32 uses fp32 fn
    tol = 5e-3 if R <= 32 else 1e-4
    torch.testing.assert_close(post, post_ref, rtol = tol, atol = tol)
    if comb:
        torch.testing.assert_close(comb_m, comb_ref, rtol = tol, atol = tol)
    else:
        assert comb_m is None
    torch.testing.assert_close(coll.float(), coll_ref, rtol = 5e-3, atol = 5e-3)
    torch.testing.assert_close(streams_test, out_ref, rtol = 5e-3, atol = 5e-3)


@pytest.mark.parametrize("R", [1, 8, 32, 48])
def test_h2_two_site_folded_norm_and_enter_leave(device, R):
    """Exercise two consecutive sites inside a TransformerBlock with hc_enter=True and hc_leave=True,
    covering deferred apply_ -> mix_norm fold (R <= 32) and unfused prefill (R > 32)."""
    H, D, iters = 2, 256, 20
    gen = torch.Generator().manual_seed(R * 97)
    x_in = (torch.randn((1, R, D), generator = gen) * 0.6).half().to(device)
    w_attn = (torch.randn((D, D), generator = gen) * 0.05).half().to(device)
    w_mlp = (torch.randn((D, D), generator = gen) * 0.05).half().to(device)

    attn_hc = _make_hc(device, H, D, iters, comb = True, seed = 11)
    mlp_hc = _make_hc(device, H, D, iters, comb = True, seed = 22)
    attn_norm = _make_norm(device, D, seed = 33)
    mlp_norm = _make_norm(device, D, seed = 44)

    class _LinStub:
        num_slices = 1
        def __init__(self, w):
            self.w = w
            self.device = w.device
        def forward(self, x, params, out_dtype = None):
            y = F.linear(x.half(), self.w)
            return y.to(out_dtype) if out_dtype is not None else y

    block = TransformerBlock(
        config = None,
        key = "test.block",
        layer_idx = 0,
        attn_hc = attn_hc,
        attn_norm = attn_norm,
        attn = _LinStub(w_attn),
        mlp_hc = mlp_hc,
        mlp_norm = mlp_norm,
        mlp = _LinStub(w_mlp),
        hc_enter = True,
        hc_leave = True,
    )
    block.device = device

    params = {}
    out = block.forward(x_in.clone(), params)
    assert "hc_pending" not in params
    assert out.shape == (1, R, D)
    assert out.dtype == torch.float

    # Exact fp32 reference: expand -> attn site -> mlp site -> mean collapse
    streams_ref = x_in.float().unsqueeze(2).expand(-1, -1, H, -1).contiguous()

    def _ref_rmsnorm(t, norm):
        t_f = t.float()
        return (t_f * torch.rsqrt(t_f.square().mean(dim = -1, keepdim = True) + norm.rms_norm_eps)) * norm.weight.float()

    p1, c1, col1 = _ref_mhc_step(streams_ref, attn_hc.fn, attn_hc.base, H, iters, 1e-6)
    y1 = F.linear(_ref_rmsnorm(col1, attn_norm).half(), w_attn)
    streams_ref = _ref_apply(streams_ref, y1, p1, c1)

    p2, c2, col2 = _ref_mhc_step(streams_ref, mlp_hc.fn, mlp_hc.base, H, iters, 1e-6)
    y2 = F.linear(_ref_rmsnorm(col2, mlp_norm).half(), w_mlp)
    streams_ref = _ref_apply(streams_ref, y2, p2, c2)

    out_ref = streams_ref.mean(dim = 2)
    torch.testing.assert_close(out, out_ref, rtol = 5e-3, atol = 5e-3)


def test_h2_pre_scale_fallback(device):
    """Non-unit pre_scale falls back cleanly to torch and scales the collapsed input."""
    H, D, R = 2, 128, 4
    gen = torch.Generator().manual_seed(7)
    streams = (torch.randn((1, R, H, D), generator = gen) * 0.5).float().to(device)
    hc = _make_hc(device, H, D, iters = 10, comb = True, pre_scale = 0.5, seed = 77)

    post_ref, comb_ref, coll_ref = _ref_mhc_step(streams, hc.fn, hc.base, H, 10, 1e-6, pre_scale = 0.5)
    post, comb_m, coll = hc.mix(streams, {})
    torch.testing.assert_close(post, post_ref, rtol = 1e-4, atol = 1e-4)
    torch.testing.assert_close(comb_m, comb_ref, rtol = 1e-4, atol = 1e-4)
    torch.testing.assert_close(coll.float(), coll_ref, rtol = 1e-4, atol = 1e-4)
