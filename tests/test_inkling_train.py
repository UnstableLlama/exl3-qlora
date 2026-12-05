"""
CPU tests for the Inkling2 training pieces (exllamav3/training/inkling.py) against the torch reference forms
of the inference modules they transcribe:

  * site_in / site_out / collapse / restart vs AttnResidual.mix_norm / apply_ / forward (CPU path), over a
    first pass and a later loop pass with message gates, one role and three, shared and per-role norms,
    push_block and loop_entry sites;
  * causal_conv vs CausalConv.forward_reference, static and dynamic taps;
  * head_clip vs HeadClip.forward_reference, with the learned scale and the log position scale;
  * rel_attention vs attn_reference (table and factored bias, per-query sinks, a window, GQA);
  * softcap_swiglu vs the kernel's formula;
  * every function is differentiable and none updates its input in place (fp64 gradcheck on the site chain).

The inference modules are built without a model: tensors are assigned where load() would put them. Needs the
compiled extension to import exllamav3.modules, but calls no kernel.

Run:  python -m pytest tests/test_inkling_train.py -q
"""
from __future__ import annotations
import pytest
import torch

from exllamav3.modules import RMSNorm
from exllamav3.modules.attn_residual import AttnResidual, MessageGate, ExpandBlockStates, stack_slots
from exllamav3.modules.short_conv import CausalConv
from exllamav3.modules.rel_bias import HeadClip
from exllamav3.modules.attention_fn.torch import attn_reference
from exllamav3.training import inkling as ink
from exllamav3.training import backbone

DIM, RANK, MAXB, K = 48, 8, 4, 4
EPS = 1e-6


class TorchNorm(RMSNorm):
    """RMSNorm that always takes its torch form (the kernel form needs CUDA)"""
    def forward(self, x, params, out_dtype = None, **kwargs):
        return self.forward_torch(x, params, out_dtype = out_dtype or torch.float)


def make_norm(g, unweighted = False):
    n = TorchNorm(None, "n", EPS, unweighted = unweighted)
    if not unweighted:
        n.weight = torch.rand(DIM, generator = g) + 0.5
    return n


def make_conv(g, channels, dynamic = False, heads = 1, features = 0):
    c = CausalConv(None, "c", 0, channels, K, dynamic = dynamic, dyn_features = features, num_heads = heads)
    w = torch.randn(channels, K, generator = g) * 0.3 * c.scale
    w[:, K - 1] += c.scale
    c.weight = w.contiguous()
    if dynamic:
        c.dyn_proj = (torch.randn(heads * K, features, generator = g) * 0.1 * c.scale).contiguous()
    return c


def make_gate(g):
    m = MessageGate(None, "g", DIM, RANK, EPS)
    m.down = torch.randn(RANK, 2 * DIM, generator = g) * DIM ** -0.5
    m.forget_t = torch.randn(RANK, DIM, generator = g) * 0.3
    m.gain_t = torch.randn(RANK, DIM, generator = g) * 0.3
    return m


def make_site(g, roles, num_blocks, n_norms, n_gates = 0, conv = True, push = False, loop_entry = False,
              has_queries = True):
    site = AttnResidual(
        None, "s", DIM, MAXB, num_blocks,
        queries = "q" if has_queries else None,
        norms = [make_norm(g) for _ in range(n_norms)],
        gates = [make_gate(g) for _ in range(n_gates)] or None,
        message_queries = [("mq", i) for i in range(n_gates)] or None,
        conv = make_conv(g, DIM) if conv else None,
        push_block = push,
        loop_entry = loop_entry,
        loop_entry_block = 1,
        loop_num_blocks = 2,
    )
    if has_queries:
        site.queries = torch.randn(roles, DIM, generator = g) * 4
    if n_gates:
        site.msg_queries = torch.randn(n_gates, DIM, generator = g) * 4
    return site


def make_stack(g, bsz = 2, seq = 7):
    slots = stack_slots(MAXB)
    return torch.randn(bsz, seq, slots, DIM, generator = g) * torch.logspace(-0.5, 1, slots).view(slots, 1)


def norm_fn(x, spec):
    xf = x * torch.rsqrt(x.square().mean(-1, keepdim = True) + spec["eps"]) * spec["scale"]
    return xf if spec["weight"] is None else xf * (spec["weight"].to(x.dtype) + spec["bias"])


def close(a, b, tol = 2e-5):
    assert a.shape == b.shape, (a.shape, b.shape)
    assert (a.double() - b.double()).abs().max().item() <= tol * max(b.abs().max().item(), 1e-6)


def ref_inputs(site, x, inst):
    """mix_norm on the CPU: (stack, list of role inputs fp32)"""
    post, _, y, _ = site.mix_norm(x.clone(), {"layer_instance": inst}, None)
    y = y.float()
    return post, ([y] if y.dim() == 3 else list(y.unbind(2)))


@pytest.mark.parametrize("roles, n_norms, n_gates, inst, loop_entry, num_blocks, has_queries", [
    (1, 1, 0, 0, False, 2, True),       # sliding-window layer outside the loop
    (3, 3, 0, 0, False, 3, True),       # full-attention layer: three roles, three norms
    (1, 1, 0, 0, False, 0, False),      # first layer: reads the running state as it is
    (1, 1, 3, 0, True, 2, True),        # looped sliding layer, first pass: one input, no messages
    (1, 1, 3, 1, True, 2, True),        # ... later pass: restart, three gated roles, one shared norm
    (3, 3, 3, 2, False, 3, True),       # looped full-attention layer, later pass
    (1, 1, 1, 1, False, 3, True),       # looped MLP site, later pass
])
def test_site_in(roles, n_norms, n_gates, inst, loop_entry, num_blocks, has_queries):
    g = torch.Generator().manual_seed(roles * 31 + n_gates * 7 + inst + num_blocks)
    site = make_site(g, roles, num_blocks, n_norms, n_gates, loop_entry = loop_entry, has_queries = has_queries)
    x = make_stack(g)
    ref_stack, ref_y = ref_inputs(site, x, inst)
    spec = ink.site_spec(site, backbone.norm_spec)
    x0 = x.clone()
    stack, y = ink.site_in(x, spec, inst > 0, norm_fn)
    assert torch.equal(x, x0), "site_in changed its input in place"
    close(stack, ref_stack, 1e-6)
    assert len(y) == len(ref_y)
    for a, b in zip(y, ref_y):
        close(a, b, 2e-3)       # the reference rounds the normed inputs to half


@pytest.mark.parametrize("push, conv", [(False, True), (True, True), (False, False)])
def test_site_out(push, conv):
    g = torch.Generator().manual_seed(11 + push + 2 * conv)
    site = make_site(g, 1, 2, 1, conv = conv, push = push)
    x = make_stack(g)
    y = torch.randn(2, 7, DIM, generator = g)
    ref = site.apply_(None, y.clone(), x.clone(), None, {})
    x0 = x.clone()
    out = ink.site_out(x, y, ink.site_spec(site, backbone.norm_spec))
    assert torch.equal(x, x0), "site_out changed its input in place"
    close(out, ref)


def test_expand_and_collapse():
    g = torch.Generator().manual_seed(5)
    h = torch.randn(2, 7, DIM, generator = g)
    close(ink.expand_block_states(h, MAXB), ExpandBlockStates(None, "e", MAXB).forward(h, {}), 0.0)
    site = make_site(g, 1, MAXB, 0, conv = False)
    x = make_stack(g)
    close(ink.collapse(x, ink.site_spec(site, backbone.norm_spec)), site.forward(x.clone(), {}, out_dtype = torch.float))


@pytest.mark.parametrize("dynamic", [False, True])
def test_causal_conv(dynamic):
    g = torch.Generator().manual_seed(3 + dynamic)
    heads, hd, feat = 4, 12, DIM
    conv = make_conv(g, heads * hd, dynamic = dynamic, heads = heads, features = feat)
    x = torch.randn(2, 9, heads * hd, generator = g)
    dyn = torch.randn(2, 9, feat, generator = g) if dynamic else None
    close(ink.causal_conv(x, ink.conv_spec(conv), dyn), conv.forward_reference(x, dyn))


@pytest.mark.parametrize("scaled, log_alpha", [(False, 0.0), (True, 0.0), (True, 0.1)])
def test_head_clip(scaled, log_alpha):
    g = torch.Generator().manual_seed(17 + scaled)
    clip = HeadClip(None, "c", threshold = 3.0, scaled = scaled, log_alpha = log_alpha, log_floor = 4)
    if scaled:
        clip.scale = torch.rand(6, 16, generator = g) + 0.5
    x = torch.randn(2, 9, 6, 16, generator = g) * torch.logspace(-1, 1, 9).view(1, 9, 1, 1)
    pos = torch.arange(9).view(1, 9).expand(2, -1) + 3
    ref = clip.forward_reference(x, {"position_ids": pos})
    close(ink.head_clip(x, ink.clip_spec(clip), pos), ref)
    norms = torch.linalg.vector_norm(ref, dim = -1)
    assert (norms > 2.9).any() and (norms < 2.0).any(), "the test should clip some vectors and pass others"


@pytest.mark.parametrize("window, extent", [(-1, 16), (5, 6), (-1, 4)])
def test_rel_attention(window, extent):
    g = torch.Generator().manual_seed(23 + extent)
    bsz, t, nq, nkv, hd, d_rel = 2, 11, 6, 2, 16, 4
    q = torch.randn(bsz, t, nq, hd, generator = g)
    k = torch.randn(bsz, t, nkv, hd, generator = g)
    v = torch.randn(bsz, t, nkv, hd, generator = g)
    states = torch.randn(bsz, t, nq, d_rel, generator = g)
    bank = torch.randn(d_rel, extent, generator = g)
    sinks = torch.randn(bsz, t, nq, generator = g)
    ref = attn_reference(q, k, v, hd ** -0.5, True, window, sinks, torch.matmul(states, bank))
    out = ink.rel_attention(q, k, v, hd ** -0.5, window, sinks, states, bank)
    close(out, ref)
    ref2 = attn_reference(q, k, v, hd ** -0.5, True, window, sinks, (states, bank))
    close(out, ref2)


def test_rel_attention_padding():
    """Right padding: a real query's output does not depend on the pad keys' content"""
    g = torch.Generator().manual_seed(29)
    bsz, t, nq, nkv, hd, d_rel = 1, 9, 4, 2, 8, 4
    mk = lambda *s: torch.randn(*s, generator = g)
    q, k, v, st, bank, sinks = mk(bsz, t, nq, hd), mk(bsz, t, nkv, hd), mk(bsz, t, nkv, hd), mk(bsz, t, nq, d_rel), mk(d_rel, 16), mk(bsz, t, nq)
    mask = torch.ones(bsz, t, dtype = torch.bool)
    mask[:, 6:] = False
    a = ink.rel_attention(q, k, v, 0.3, -1, sinks, st, bank, key_mask = mask)
    k2, v2 = k.clone(), v.clone()
    k2[:, 6:] += 5.0
    v2[:, 6:] -= 3.0
    b = ink.rel_attention(q, k2, v2, 0.3, -1, sinks, st, bank, key_mask = mask)
    close(a[:, :6], b[:, :6], 0.0)
    assert torch.isfinite(a).all()


def test_softcap_swiglu():
    g = torch.Generator().manual_seed(31)
    a, u = torch.randn(50, generator = g) * 6, torch.randn(50, generator = g) * 40
    ref = 4.0 * torch.tanh(a / 4.0) * torch.sigmoid(a) * 25.0 * torch.tanh(u / 25.0)
    close(ink.softcap_swiglu(a, u, 4.0, 25.0), ref, 1e-6)
    assert ink.softcap_swiglu(a.to(torch.bfloat16), u.to(torch.bfloat16), 4.0, 25.0).dtype == torch.bfloat16


def test_gradcheck_site_chain():
    """A looped layer's later pass end to end in fp64: restart, mix, gates, norms, conv, stack update"""
    g = torch.Generator().manual_seed(37)
    site = make_site(g, 1, 2, 1, n_gates = 3, loop_entry = True)
    spec = ink.site_spec(site, backbone.norm_spec)
    proj = torch.randn(DIM, DIM, generator = g, dtype = torch.double) * 0.2

    def f(x):
        stack, ins = ink.site_in(x, spec, True, norm_fn)
        y = sum(ins) @ proj
        return ink.site_out(stack, y, spec)

    x = make_stack(g, bsz = 1, seq = 3).double().requires_grad_(True)
    assert torch.autograd.gradcheck(f, (x,), eps = 1e-6, atol = 1e-5, nondet_tol = 1e-7)


def test_gradcheck_attention():
    g = torch.Generator().manual_seed(41)
    bsz, t, nq, nkv, hd, d_rel = 1, 4, 2, 1, 4, 2
    mk = lambda *s: torch.randn(*s, generator = g, dtype = torch.double)
    bank = mk(d_rel, 3)
    conv = make_conv(g, nkv * hd, dynamic = True, heads = nkv, features = 6)
    cspec = ink.conv_spec(conv)
    clip = {"threshold": 1.5, "scale": None, "log_alpha": 0.0, "log_floor": 0.0}
    dyn = mk(bsz, t, 6)

    def f(q, k, v, st, sinks):
        k = ink.causal_conv(k.reshape(bsz, t, -1), cspec, dyn).view(bsz, t, nkv, hd)
        return ink.rel_attention(ink.head_clip(q, clip), ink.head_clip(k, clip), v, 0.5, -1, sinks, st, bank)

    args = tuple(a.requires_grad_(True) for a in (mk(bsz, t, nq, hd), mk(bsz, t, nkv, hd), mk(bsz, t, nkv, hd), mk(bsz, t, nq, d_rel), mk(bsz, t, nq)))
    assert torch.autograd.gradcheck(f, args, eps = 1e-6, atol = 1e-5, nondet_tol = 1e-7)
