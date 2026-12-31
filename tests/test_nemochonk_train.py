"""
CPU checks of the NemoChonk pieces of the native training forward against
index-for-index transcriptions of the inference kernels / module torch paths:

* Gated DeltaProduct expansion and gates (``gdn.cu`` ``gdp_expand_conv_kernel``,
  ``gdp_ba_gate_op_kernel``)
* gate-first grouped GatedRMSNorm (``GatedRMSNorm.forward_torch``)
* Wide Residual read / write (``WideResidual.mix_norm`` / ``apply_``)
* clamped ReLU^2 (``_clamped_relu2``)

No GPU, no extension, no model.
"""

import importlib.util
import math
import os

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.nogpu

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    path = os.path.join(_HERE, "..", "exllamav3", "training", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_nemochonk_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gdn = _load("gdn")
hc = _load("hyperconnections")


def test_gdp_expand_matches_kernel_indexing():
    torch.manual_seed(0)
    b, t, nk, nv, dk, dv, P = 2, 3, 2, 2, 4, 3, 3
    k_dim, v_dim = nk * dk, nv * dv
    x = torch.randn(b, t, k_dim * (1 + P) + v_dim * P)
    q, k, v = gdn.gdp_expand_qkv(x, nk, nv, dk, dv, P)

    # gdp_expand_conv_kernel: one packed step row [q | k | v] per (token, p)
    ref = torch.zeros(b, t * P, 2 * k_dim + v_dim)
    for bi in range(b):
        for r in range(t):
            src = x[bi, r]
            for p in range(P):
                dst = ref[bi, r * P + p]
                for j in range(2 * k_dim + v_dim):
                    if j < k_dim:
                        dst[j] = src[j] if p == P - 1 else 0.0
                    elif j < 2 * k_dim:
                        kh, d = divmod(j - k_dim, dk)
                        dst[j] = src[k_dim + (kh * P + p) * dk + d]
                    else:
                        vh, d = divmod(j - 2 * k_dim, dv)
                        dst[j] = src[k_dim * (1 + P) + (vh * P + p) * dv + d]
    got = torch.cat([q.flatten(2), k.flatten(2), v.flatten(2)], dim=-1)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("lower_bound", [None, -0.5])
def test_gdp_beta_g_matches_kernel(lower_bound):
    torch.manual_seed(1)
    b, t, nv, P, beta_scale = 2, 4, 3, 3, 2.0
    b_raw = torch.randn(b, t, nv * P)
    a_raw = torch.randn(b, t, nv) * 2
    a_log, dt_bias = torch.randn(nv), torch.randn(nv)
    beta, g = gdn.gdp_beta_g(b_raw, a_raw, a_log, dt_bias, P, beta_scale, lower_bound)
    assert beta.shape == g.shape == (b, t * P, nv)
    for bi in range(b):
        for r in range(t):
            for p in range(P):
                for h in range(nv):
                    rb = torch.sigmoid(b_raw[bi, r, h * P + p]) * beta_scale
                    assert math.isclose(beta[bi, r * P + p, h].item(), rb.item(), rel_tol=1e-6)
                    if p == 0:
                        gv = -F.softplus(a_raw[bi, r, h] + dt_bias[h]) * torch.exp(a_log[h])
                        if lower_bound is not None and gv < lower_bound:
                            gv = torch.tensor(lower_bound)
                        assert math.isclose(g[bi, r * P + p, h].item(), gv.item(),
                                            rel_tol=1e-5, abs_tol=1e-7)
                    else:
                        assert g[bi, r * P + p, h].item() == 0.0


def test_gdp_scan_with_one_step_is_the_plain_delta_rule():
    """P == 1 must reduce to the Qwen GDN layer: same gates, same scan."""
    torch.manual_seed(2)
    b, t, nk, dk, dv = 1, 5, 2, 4, 3
    x = torch.randn(b, t, nk * dk * 2 + nk * dv)
    q, k, v = gdn.gdp_expand_qkv(x, nk, nk, dk, dv, 1)
    q0, k0, v0 = torch.split(x, [nk * dk, nk * dk, nk * dv], dim=-1)
    assert torch.equal(q, q0.view(b, t, nk, dk)) and torch.equal(k, k0.view(b, t, nk, dk))
    assert torch.equal(v, v0.view(b, t, nk, dv))
    b_raw, a_raw = torch.randn(b, t, nk), torch.randn(b, t, nk)
    a_log, dt = torch.randn(nk), torch.randn(nk)
    beta, g = gdn.gdp_beta_g(b_raw, a_raw, a_log, dt, 1)
    beta0, g0 = gdn.gdn_beta_g(b_raw, a_raw, a_log, dt)
    assert torch.equal(beta, beta0) and torch.equal(g, g0)


def test_gdp_scan_differentiable():
    torch.manual_seed(3)
    b, t, n, dk, dv, P = 1, 3, 2, 4, 2, 3
    x = torch.randn(b, t, n * dk * (1 + P) + n * dv * P, dtype=torch.float64, requires_grad=True)
    b_raw = torch.randn(b, t, n * P, dtype=torch.float64, requires_grad=True)
    a_raw = torch.randn(b, t, n, dtype=torch.float64, requires_grad=True)
    a_log, dt = torch.randn(n, dtype=torch.float64), torch.randn(n, dtype=torch.float64)

    def fn(x, b_raw, a_raw):
        q, k, v = gdn.gdp_expand_qkv(x, n, n, dk, dv, P)
        beta = torch.sigmoid(b_raw).view(b, t, n, P).permute(0, 1, 3, 2).reshape(b, t * P, n)
        g0 = -a_log.exp() * F.softplus(a_raw + dt)
        g = torch.cat([g0.unsqueeze(2), g0.new_zeros(b, t, P - 1, n)], dim=2).reshape(b, t * P, n)
        return gdn.gdn_delta_rule_reference(q, k, v, g, beta)[:, P - 1::P]

    assert torch.autograd.gradcheck(fn, (x, b_raw, a_raw), eps=1e-6, atol=1e-5)


def test_gate_first_grouped_norm_matches_module_torch_path():
    torch.manual_seed(4)
    b, t, nv, dv, eps = 2, 3, 4, 8, 1e-5
    x, gate = torch.randn(b, t, nv, dv), torch.randn(b, t, nv, dv)
    weight = torch.randn(nv * dv)
    spec = {"weight": weight.view(nv, dv), "eps": eps, "bias": 0.0, "scale": 1.0,
            "gate_activation": "silu", "gate_first": True}
    got = gdn.gdn_gated_rmsnorm(x, spec, gate)
    # GatedRMSNorm.forward_torch, gate_first branch
    h = x.float() * F.silu(gate.float())
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    ref = weight.view(nv, -1).float() * h
    assert torch.allclose(got, ref, atol=1e-6)


def test_wide_residual_read_write_match_module():
    torch.manual_seed(5)
    b, t, H, d, max_forget = 2, 3, 3, 8, 0.1
    read, write, ret = torch.randn(H), torch.randn(H), torch.randn(H)
    # WideResidual._precompute
    alpha = torch.sigmoid(read).view(1, 1, H, 1)
    w = (2.0 * torch.sigmoid(write)).view(1, 1, H, 1)
    gamma = (1.0 - max_forget * torch.sigmoid(-ret)).view(1, 1, H, 1)
    spec = {"kind": "wide", "hc_mult": H, "alpha": alpha.view(H), "w": w.view(H),
            "gamma": gamma.view(H)}
    streams, y = torch.randn(b, t, H, d), torch.randn(b, t, d)
    assert torch.allclose(hc.wide_read(streams, spec), (streams * alpha).sum(dim=2))
    # WideResidual.apply_: x * comb + post * y.unsqueeze(2)
    assert torch.allclose(hc.wide_write(streams, y, spec), streams * gamma + w * y.unsqueeze(2))
    # out of place: the input stack is untouched
    before = streams.clone()
    hc.wide_write(streams, y, spec)
    assert torch.equal(streams, before)


# --- Hy4 Flash pieces --------------------------------------------------------

ple = _load("ple")


def test_identity_hc_matches_module_torch_path():
    torch.manual_seed(6)
    b, t, H, d = 2, 3, 4, 8
    fn, base, scale = torch.randn(2 * H, H * d), torch.randn(2 * H), torch.randn(2)
    rms_eps, hc_eps, post_scale, post_eps = 1e-5, 1e-6, 2.0, 1e-6
    spec = {"kind": "identity", "hc_mult": H, "eps": rms_eps, "hc_eps": hc_eps,
            "pre_scale": 1.0, "post_scale": post_scale, "post_eps": post_eps,
            "fn": fn, "base": base, "scale": scale}
    streams, y = torch.randn(b, t, H, d), torch.randn(b, t, d)
    post, collapsed = hc.identity_hc_mix(streams, spec)
    # HyperConnection._mix_identity, torch branch
    flat = streams.flatten(2)
    inv = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mix = F.linear(flat, fn) * inv
    pre = torch.sigmoid(mix[..., :H] * scale[0] + base[:H]) + hc_eps
    post_ref = post_scale * torch.sigmoid(mix[..., H:] * scale[1] + base[H:]) + post_eps
    coll_ref = torch.matmul(pre.unsqueeze(-2), streams).squeeze(-2)
    assert torch.allclose(post, post_ref, atol=1e-6) and torch.allclose(collapsed, coll_ref, atol=1e-5)
    # HyperConnection.apply_, comb is None
    assert torch.allclose(hc.identity_hc_apply(streams, y, post),
                          post_ref.unsqueeze(-1) * y.float().unsqueeze(-2) + streams, atol=1e-6)


def _rms(x, spec):
    xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + spec["eps"])
    return xn if spec["weight"] is None else xn * (spec["weight"] + spec["bias"])


def test_convless_engram_delta_matches_reference_order():
    """PLELayer.forward_streams (head_norm) + forward_streams_reference with a
    value norm, branch scales and no conv (the Hy4 Engram configuration)."""
    torch.manual_seed(7)
    b, t, H, d, nh, hd = 2, 3, 4, 8, 4, 6
    eps = 1e-6
    key_w, val_w = torch.randn(H * d, nh * hd) * 0.2, torch.randn(d, nh * hd) * 0.2
    ns = lambda w: {"weight": w, "eps": eps, "bias": 0.0, "scale": 1.0}
    spec = {"hc_mult": H, "hidden_size": d, "gate_scale": d ** -0.5, "dilation": 3,
            "kernel": 0, "conv_w": None, "norm_conv": None,
            "norm_key": ns(torch.randn(H, d)), "norm_query": ns(torch.randn(H, d)),
            "head_norm": ns(torch.randn(nh, hd)), "num_heads": nh,
            "value_norm": ns(torch.randn(d)), "branch_scales": torch.randn(H, d),
            "off_token_id": 0}
    streams, emb = torch.randn(b, t, H, d), torch.randn(b, t, nh * hd)
    got = ple.ple_delta(streams, emb, spec, lambda x: F.linear(x, key_w),
                        lambda x: F.linear(x, val_w), _rms, torch.float32)

    e = _rms(emb.view(b, t, nh, hd), spec["head_norm"]).flatten(-2)
    key = _rms(F.linear(e, key_w).view(b, t, H, d), spec["norm_key"])
    value = _rms(F.linear(e, val_w), spec["value_norm"])
    query = _rms(streams, spec["norm_query"])
    g = (query * key).sum(-1) * spec["gate_scale"]
    s = torch.sigmoid(torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min=1e-6)))
    ref = s.unsqueeze(-1) * value.unsqueeze(-2)
    ref = ref + spec["branch_scales"] * value.unsqueeze(2)
    assert torch.allclose(got, ref, atol=1e-5)


# --- NemoChonk DSA sparse attention (>2k sequences) -------------------------

dsa_sparse = _load("dsa_sparse")


def test_dsa_sparse_attend_matches_masked_dense_and_gradcheck():
    torch.manual_seed(10)
    b, t, nq, nkv, hd, budget = 2, 10, 4, 1, 8, 4
    sm_scale = hd ** -0.5

    q_idx = torch.randn(b, t, 3, 6)
    w_idx = torch.randn(b, t, 3)
    k_idx = torch.randn(b, t, 6)
    indices = dsa_sparse.select_dsa_indices_ref(
        q_idx, w_idx, k_idx, token_budget=budget, weight_scale=(3 * 6) ** -0.5
    )
    assert indices.shape == (b * t, 32)

    q = torch.randn(b, t, nq, hd, dtype=torch.float64, requires_grad=True)
    k = torch.randn(b, t, nkv, hd, dtype=torch.float64, requires_grad=True)
    v = torch.randn(b, t, nkv, hd, dtype=torch.float64, requires_grad=True)

    got = dsa_sparse.dsa_sparse_attend(q, k, v, indices, sm_scale)

    # Compare against explicit [b, nq, t, t] masked attention
    ref_out = torch.empty_like(got)
    idx_bt = indices.view(b, t, -1)
    for bi in range(b):
        mask = torch.zeros((t, t), dtype=torch.bool)
        for r in range(t):
            sel = idx_bt[bi, r]
            sel = sel[sel >= 0] - bi * t
            mask[r, sel.long()] = True
        qb = q[bi].transpose(0, 1)                                # [nq, t, hd]
        kb = k[bi].repeat_interleave(nq // nkv, dim=1).transpose(0, 1)
        vb = v[bi].repeat_interleave(nq // nkv, dim=1).transpose(0, 1)
        sc = torch.matmul(qb, kb.transpose(-1, -2)) * sm_scale
        sc = sc.masked_fill(~mask.unsqueeze(0), float("-inf"))
        pr = torch.softmax(sc, dim=-1)
        ref_out[bi] = torch.matmul(pr, vb).transpose(0, 1)

    assert torch.allclose(got, ref_out, atol=1e-10, rtol=1e-10)
    assert torch.autograd.gradcheck(
        lambda qq, kk, vv: dsa_sparse.dsa_sparse_attend(qq, kk, vv, indices, sm_scale),
        (q, k, v),
        eps=1e-6,
        atol=1e-5,
    )

