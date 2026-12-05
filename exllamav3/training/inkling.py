"""
Differentiable pieces of the Inkling2 family (Inkling-2-Mini / -Small, looped): plain-torch, autograd-capable
transcriptions of the torch reference forms of the inference modules, which are the oracles the CPU tests
compare against (tests/test_inkling_train.py):

    block attention residuals     modules/attn_residual.py   AttnResidual._mix / mix_norm / apply_ / _restart,
                                                             MessageGate.forward, ExpandBlockStates.forward
    short causal convolutions     modules/short_conv.py      CausalConv.forward_reference
    head clip, log position scale modules/rel_bias.py        HeadClip.forward_reference
    relative bias + sink logit    modules/attention_fn/torch.py  attn_reference
    softcapped SwiGLU             exllamav3_ext/activation_kernels.cuh  _softcap_swiglu

The spec builders read the loaded inference modules into plain dicts of frozen tensors (laundered out of
inference mode), the same way backbone.norm_spec does for norms. Nothing here is trainable: the adapters sit on
the Linears the block forward wraps (native_llama._inkling_forward).

The residual state between blocks is the inference stack, (bsz, seq, slots, hidden) fp32:

    slot 0                      running state of the current block
    slots 1 .. max_blocks       block states
    slots max_blocks + 1, + 2   looped models: the two states a pass hands to the next one

Every update here is out of place (autograd, gradient checkpointing); the inference modules update the stack
in place.
"""
from __future__ import annotations
from typing import Callable, Optional
import torch
import torch.nn.functional as F

SLOT_STATE = 0
SLOT_BLOCKS = 1
NUM_PREV = 2


def _frozen(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if t is None else t.detach().clone()


def _acc(x: torch.Tensor) -> torch.dtype:
    """fp32 like the inference stack, fp64 kept for the gradcheck tier"""
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim = -1, keepdim = True) + eps)


# --- specs -------------------------------------------------------------------------------------------------

def conv_spec(conv) -> Optional[dict]:
    """CausalConv -> its folded taps: weight (channels, kernel) in conv1d order (last tap = current token,
    residual and scale folded in), and for a dynamic conv the per-head tap projection (heads * kernel,
    features), scale folded in"""
    if conv is None:
        return None
    assert conv.weight is not None, f"{conv.key}: CausalConv not loaded (load the model first)"
    return {
        "weight": _frozen(conv.weight),
        "kernel": int(conv.kernel_size),
        "dynamic": bool(conv.dynamic),
        "dyn_proj": _frozen(conv.dyn_proj) if conv.dynamic else None,
        "num_heads": int(conv.num_heads),
    }


def clip_spec(clip) -> Optional[dict]:
    """HeadClip -> threshold, optional learned (heads, dim) scale, log position scale"""
    if clip is None:
        return None
    assert not clip.scaled or clip.scale is not None, f"{clip.key}: HeadClip not loaded (load the model first)"
    return {
        "threshold": float(clip.threshold),
        "scale": _frozen(clip.scale) if clip.scaled else None,
        "log_alpha": float(clip.log_alpha or 0.0),
        "log_floor": float(clip.log_floor or 0),
    }


def site_spec(site, norm_spec: Callable) -> dict:
    """AttnResidual site (or the final collapse) -> frozen queries, role norms, message gates, output conv"""
    assert site.key_queries is None or site.queries is not None, \
        f"{site.key}: AttnResidual not loaded (load the model first)"
    gates = []
    for g in site.gates:
        assert g.down is not None, f"{g.key}: MessageGate not loaded (load the model first)"
        gates.append({
            "down": _frozen(g.down),            # (rank, 2 * hidden)
            "forget_t": _frozen(g.forget_t),    # (rank, hidden)
            "gain_t": _frozen(g.gain_t),        # (rank, hidden)
            "eps": float(g.rms_norm_eps),
        })
    if gates:
        assert site.msg_queries is not None and site.msg_queries.shape[0] == len(gates), \
            f"{site.key}: one message query per gate expected"
    if site.loop_entry:
        assert site.loop_num_blocks == NUM_PREV, \
            f"{site.key}: the message slots hold the loop's later block states and its final state"
    return {
        "hidden": int(site.hidden_size),
        "max_blocks": int(site.max_blocks),
        "num_blocks": int(site.num_blocks),
        "mix_eps": float(site.mix_eps),
        "queries": _frozen(site.queries),                               # (roles, hidden) or None
        "msg_queries": _frozen(site.msg_queries) if gates else None,    # (gates, hidden)
        "gates": gates,
        "norms": [norm_spec(n) for n in site.norms],
        "conv": conv_spec(site.conv),
        "push_block": bool(site.push_block),
        "loop_entry": bool(site.loop_entry),
        "loop_entry_block": int(site.loop_entry_block),
        "loop_num_blocks": int(site.loop_num_blocks),
    }


# --- block attention residuals -----------------------------------------------------------------------------

def expand_block_states(x: torch.Tensor, max_blocks: int) -> torch.Tensor:
    """(bsz, seq, hidden) -> the residual stack with the state in slot 0 (ExpandBlockStates.forward)"""
    bsz, seq_len, dim = x.shape
    x = x.to(_acc(x))
    pad = x.new_zeros((bsz, seq_len, max_blocks + NUM_PREV, dim))
    return torch.cat((x.unsqueeze(2), pad), dim = 2)


def mix(states: torch.Tensor, queries: torch.Tensor, eps: float, hidden: int) -> torch.Tensor:
    """states (bsz, seq, n, hidden) -> (bsz, seq, roles, hidden): per query, a softmax mix over the RMS-normed
    states (AttnResidual._mix)"""
    states = rms(states, eps)
    queries = queries.to(states.dtype)
    w = torch.softmax(torch.matmul(states, queries.T) * hidden ** -0.5, dim = 2)
    return torch.matmul(w.transpose(2, 3), states)


def _sources(x: torch.Tensor, num_blocks: int) -> torch.Tensor:
    if num_blocks == 0:
        return x[:, :, SLOT_STATE : SLOT_STATE + 1]
    return torch.cat((x[:, :, SLOT_BLOCKS : SLOT_BLOCKS + num_blocks], x[:, :, SLOT_STATE : SLOT_STATE + 1]), dim = 2)


def restart(x: torch.Tensor, spec: dict) -> torch.Tensor:
    """Later pass through the looped range: previous pass's later block states and final state -> message
    slots, running state <- state at loop entry (AttnResidual._restart)"""
    prev = SLOT_BLOCKS + spec["max_blocks"]
    entry = SLOT_BLOCKS + spec["loop_entry_block"]
    n = spec["loop_num_blocks"] - 1
    slots = list(x.unbind(2))
    old = list(slots)
    for i in range(n):
        slots[prev + i] = old[entry + 1 + i]
    slots[prev + n] = old[SLOT_STATE]
    slots[SLOT_STATE] = old[entry]
    return torch.stack(slots, dim = 2)


def message_gate(x: torch.Tensor, message: torch.Tensor, gate: dict) -> torch.Tensor:
    """(1 - tanh(F d)) * x + tanh(G d) * m with d = D cat(rms(x), rms(m)) (MessageGate.forward)"""
    dt = x.dtype
    d = torch.cat((rms(x, gate["eps"]), rms(message, gate["eps"])), dim = -1)
    d = F.linear(d, gate["down"].to(dt))
    forget = torch.tanh(torch.matmul(d, gate["forget_t"].to(dt)))
    gain = torch.tanh(torch.matmul(d, gate["gain_t"].to(dt)))
    return (1.0 - forget) * x + gain * message


def site_in(x: torch.Tensor, spec: dict, later_pass: bool, norm_fn: Callable) -> tuple[torch.Tensor, list]:
    """Before the sublayer (AttnResidual.mix_norm): mix the block states and the running state with the
    site's queries, blend in the loop messages on a later pass, apply the role norms. Returns the stack
    (replaced by a loop restart) and one fp32 input per role; norm_fn(x, norm spec) -> normed x."""
    x = x.to(_acc(x))
    later_pass = bool(later_pass) and bool(spec["gates"])
    if spec["loop_entry"] and later_pass:
        x = restart(x, spec)
    if spec["queries"] is None:
        y = [x[:, :, SLOT_STATE]]
    else:
        y = list(mix(_sources(x, spec["num_blocks"]), spec["queries"], spec["mix_eps"], spec["hidden"]).unbind(2))
    if later_pass:
        prev = SLOT_BLOCKS + spec["max_blocks"]
        messages = mix(x[:, :, prev : prev + NUM_PREV], spec["msg_queries"], spec["mix_eps"], spec["hidden"])
        y = [message_gate(y[min(i, len(y) - 1)], messages[:, :, i], g) for i, g in enumerate(spec["gates"])]
    norms = spec["norms"]
    if norms:
        y = [norm_fn(y_, norms[min(i, len(norms) - 1)]) for i, y_ in enumerate(y)]
    return x, y


def site_out(x: torch.Tensor, y: torch.Tensor, spec: dict) -> torch.Tensor:
    """After the sublayer (AttnResidual.apply_): output convolution, then add to the running state; a site
    with push_block first moves the running state to the next block state slot and starts over from y"""
    acc = _acc(x)
    y = causal_conv(y.to(acc), spec["conv"]) if spec["conv"] is not None else y.to(acc)
    slots = list(x.unbind(2))
    if spec["push_block"]:
        slots[SLOT_BLOCKS + spec["num_blocks"]] = slots[SLOT_STATE]
        slots[SLOT_STATE] = y
    else:
        slots[SLOT_STATE] = slots[SLOT_STATE] + y
    return torch.stack(slots, dim = 2)


def collapse(x: torch.Tensor, spec: dict) -> torch.Tensor:
    """The final collapse before the model norm (AttnResidual.forward): one mix, (bsz, seq, hidden)"""
    x = x.to(_acc(x))
    return mix(_sources(x, spec["num_blocks"]), spec["queries"], spec["mix_eps"], spec["hidden"])[:, :, 0]


# --- short causal convolution ------------------------------------------------------------------------------

def causal_conv(x: torch.Tensor, spec: dict, dyn_input: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(bsz, seq, channels) over a whole sequence starting from zeros (CausalConv.forward_reference); a
    dynamic conv adds per-token taps, projected from dyn_input (bsz, seq, features) and shared within a head"""
    bsz, seq_len, ch = x.shape
    k = spec["kernel"]
    x = x.to(_acc(x))
    xp = F.pad(x, (0, 0, k - 1, 0))
    taps = spec["weight"].to(x.dtype).T             # (kernel, channels), taps[j] on the input k - 1 - j back
    y = None
    if spec["dynamic"]:
        nh = spec["num_heads"]
        dyn = F.linear(dyn_input.to(x.dtype), spec["dyn_proj"].to(x.dtype)).view(bsz, seq_len, nh, k)
        for j in range(k):
            w = taps[j].view(nh, -1) + dyn[..., k - 1 - j].unsqueeze(-1)
            term = (xp[:, j : j + seq_len].reshape(bsz, seq_len, nh, -1) * w).reshape(bsz, seq_len, ch)
            y = term if y is None else y + term
    else:
        for j in range(k):
            term = xp[:, j : j + seq_len] * taps[j]
            y = term if y is None else y + term
    return y


# --- attention: head clip, relative bias, sink logit -------------------------------------------------------

def head_clip(x: torch.Tensor, spec: dict, positions: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-head L2 clip (HeadClip.forward_reference): optional learned scale, vectors longer than the
    threshold scaled down to it, then tau = 1 + alpha * log(max((position + 1) / floor, 1)).
    x (bsz, seq, heads, dim); positions (bsz, seq)"""
    x = x.to(_acc(x))
    if spec["scale"] is not None:
        x = x * spec["scale"].to(x.dtype)
    norm = torch.linalg.vector_norm(x, dim = -1, keepdim = True)
    x = x * (spec["threshold"] / (norm + 1e-6)).clamp(max = 1.0)
    if spec["log_alpha"]:
        assert positions is not None, "head_clip: the log position scale needs the query positions"
        tau = 1.0 + spec["log_alpha"] * torch.log(((positions + 1).to(x.dtype) / spec["log_floor"]).clamp(min = 1.0))
        x = x * tau.view(tau.shape[0], -1, 1, 1)
    return x


def rel_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    window_left: int = -1,
    sinks: Optional[torch.Tensor] = None,
    rel_states: Optional[torch.Tensor] = None,
    rel_bank: Optional[torch.Tensor] = None,
    key_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Causal attention over one whole sequence per row, scores and softmax in fp32 (attn_reference with a
    factored bias). q (bsz, seq, q_heads, dim), k/v (bsz, seq, kv_heads, dim) -> (bsz, seq, q_heads, dim).

    window_left: keys further back than this many positions are masked, -1 for no window
    sinks: (bsz, seq, q_heads), one extra logit per query that joins the softmax without a value
    rel_states (bsz, seq, q_heads, d_rel) and rel_bank (d_rel, extent): the bias states @ bank is added to
        the logit of the key `distance` positions back for 0 <= distance < extent
    key_mask: (bsz, seq) bool, False on padding keys
    """
    bsz, t, nq, _ = q.shape
    nkv = k.shape[2]
    acc = _acc(q)
    qf = q.to(acc).transpose(1, 2)                                              # (bsz, nq, t, dim)
    kf = k.to(acc).transpose(1, 2).repeat_interleave(nq // nkv, 1).transpose(-1, -2)
    vf = v.to(acc).transpose(1, 2).repeat_interleave(nq // nkv, 1)
    scores = torch.matmul(qf, kf) * sm_scale                                    # (bsz, nq, t, t)
    pos = torch.arange(t, device = q.device)
    dist = pos[:, None] - pos[None, :]                                          # query - key
    if rel_states is not None:
        extent = rel_bank.shape[-1]
        n = min(extent, t)                      # distances reachable in this sequence
        table = torch.matmul(rel_states.to(acc), rel_bank.to(acc)[:, :n]).transpose(1, 2)   # (bsz, nq, t, n)
        idx = dist.clamp(0, n - 1).expand(bsz, nq, -1, -1)
        scores = scores + table.gather(-1, idx).masked_fill((dist < 0) | (dist >= extent), 0.0)
    mask = dist < 0
    if window_left >= 0:
        mask = mask | (dist > window_left)
    scores = scores.masked_fill(mask, float("-inf"))
    if key_mask is not None:
        scores = scores.masked_fill(~key_mask.to(q.device)[:, None, None, :], float("-inf"))
    if sinks is not None:
        s = sinks.to(acc).transpose(1, 2).unsqueeze(-1)                         # (bsz, nq, t, 1)
        w = torch.softmax(torch.cat((scores, s), dim = -1), dim = -1)[..., :-1]
    else:
        w = torch.softmax(scores, dim = -1)
    return torch.matmul(w, vf).transpose(1, 2)


# --- MLP ---------------------------------------------------------------------------------------------------

def softcap_swiglu(g: torch.Tensor, u: torch.Tensor, limit_g: float, limit_u: float) -> torch.Tensor:
    """softcap(g, Lg) * sigmoid(g) * softcap(u, Lu), softcap(x, c) = c * tanh(x / c); the sigmoid sees the raw
    gate (the inference _softcap_swiglu kernel). Computed in fp32, returned in the input dtype."""
    acc = _acc(g)
    gf, uf = g.to(acc), u.to(acc)
    out = (limit_g * torch.tanh(gf / limit_g)) * torch.sigmoid(gf) * (limit_u * torch.tanh(uf / limit_u))
    return out.to(g.dtype)
