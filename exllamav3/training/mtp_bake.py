"""
Bake trained MTP LoRA deltas into EXL3 weights + atomic overlay persistence
and live hot-swap.

Why this exists
---------------
During continual MTP adaptation, a lightweight LoRA on the single-block MTP
draft head tracks the user's evolving workload live. Periodically (during idle
time), :func:`bake_mtp` merges those trained deltas into the MTP weights,
re-quantizes them with EXL3's calibration-free trellis encoder (MTP layers in
EXL3 are always quantized without a trunk calibration pass), writes an atomic
standalone ``mtp.safetensors`` overlay to disk, and hot-swaps ``draft_model``
in VRAM with **zero runtime LoRA overhead** at inference.

Zero generational requantization drift
--------------------------------------
Repeatedly running ``dequant(W_q_prev) + delta -> requant -> W_q_next`` would
accumulate trellis rounding noise over dozens of idle bake cycles. To prevent
this, :class:`MTPBakeState` snapshots the original unadapted MTP linear weights
into fp32 host-RAM masters (optionally persisted as ``mtp_master.safetensors``
beside the baked overlay). Every bake updates the clean master in host RAM
(``W_master += delta``) and quantizes *once* from the clean master.

Rollback & restart persistence
------------------------------
:func:`load_baked_mtp` registers a baked ``mtp.safetensors`` overlay on a
``Config``'s :class:`SafetensorsCollection`, stripping stale sibling subkeys
(e.g. ``.su``/``.sv``/``.mcg``/``.mul1``/``.trellis``/``.weight``) so changing
bitrates or codebooks (or even baking to 16-bit fp16) never collides with the
base shards. Calling :func:`load_baked_mtp` before ``draft_model.load(...)``
restores the baked MTP head on restart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
import os
import time
from typing import Callable, Optional, Sequence

import torch

from . import backbone
from .qlora_linear import init_lora_a_

# Subkeys that define a Linear's weight storage in SafetensorsCollection.
# Stripped per overridden linear base key before applying an overlay so format
# or codebook changes (e.g. EXL3 <-> FP16, mcg <-> mul1, su/sv <-> suh/svh)
# never leave stale sibling keys behind.
LINEAR_STORAGE_SUBKEYS = (
    ".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1", ".weight",
)
_ALL_LINEAR_SUBKEYS = LINEAR_STORAGE_SUBKEYS + (".bias",)


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], path: str) -> None:
    from safetensors.torch import save_file
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    try:
        save_file(cpu_tensors, tmp)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def _base_linear_keys(tensor_keys: Sequence[str]) -> set[str]:
    """Extract Linear base keys (e.g. ``'mtp.fc'``) from safetensors keys."""
    bases: set[str] = set()
    for k in tensor_keys:
        for suf in _ALL_LINEAR_SUBKEYS:
            if k.endswith(suf):
                bases.add(k[:-len(suf)])
                break
    return bases


def _strip_linear_keys_from_stc(stc, base_keys: set[str]) -> dict[str, str]:
    """Remove any existing storage subkeys for ``base_keys`` from
    ``stc.tensor_file_map``, returning the removed entries so callers can
    restore them if needed. Invalidates the cached key trie."""
    removed: dict[str, str] = {}
    tfm = getattr(stc, "tensor_file_map", None)
    if not isinstance(tfm, dict):
        return removed
    for base in base_keys:
        for suf in LINEAR_STORAGE_SUBKEYS:
            full = base + suf
            if full in tfm:
                removed[full] = tfm.pop(full)
    # Invalidate SafetensorsCollection's cached marisa trie if built.
    stc.__dict__.pop("_get_tensor_file_map_trie", None)
    return removed


def _read_safetensors_keys(path: str) -> list[str]:
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        return list(f.keys())


def load_baked_mtp(config, overlay_path: str) -> int:
    """Register a baked ``mtp.safetensors`` overlay on ``config.stc`` so
    subsequent ``draft_model.load(...)`` calls load the baked MTP weights
    instead of the base checkpoint's MTP tensors.

    Strips stale sibling storage keys (e.g. ``.trellis``/``.su``/``.mcg``/
    ``.weight``) for every Linear covered by ``overlay_path`` so switching
    between EXL3 bitrates, codebooks, or unquantized FP16 works cleanly.

    Returns the number of tensor keys registered from ``overlay_path``.
    """
    if not os.path.isfile(overlay_path):
        raise FileNotFoundError(f"Baked MTP overlay not found: {overlay_path}")
    keys = _read_safetensors_keys(overlay_path)
    if not keys:
        raise ValueError(f"Baked MTP overlay contains no tensors: {overlay_path}")
    stc = config.stc
    _strip_linear_keys_from_stc(stc, _base_linear_keys(keys))
    stc.add_tensor_files(overlay_path, warn_if_override=False)
    stc.__dict__.pop("_get_tensor_file_map_trie", None)
    return len(keys)


def _linear_spec(linear) -> dict:
    """Record a native Linear's original quantization settings before baking."""
    inner = getattr(linear, "inner", None)
    qt = getattr(inner, "quant_type", None)
    bias = None
    get_bias = getattr(inner, "get_bias_tensor", None)
    if get_bias is not None:
        b = get_bias()
        if b is not None:
            bias = b.detach().cpu().contiguous()
    if qt == "exl3":
        k = getattr(inner, "K", 4)
        mul1 = bool(getattr(inner, "mul1", False))
        mcg = bool(getattr(inner, "mcg", False))
    else:
        k = 16
        mul1 = True
        mcg = False
    return {
        "K": k,
        "mul1": mul1,
        "mcg": mcg,
        "bias": bias,
        "quant_type": qt or "fp16",
    }


def _wrapper_delta_cpu(w) -> torch.Tensor:
    """Exact fp32 CPU adapter delta ``[in_features, out_features]`` for one
    adapted ``DiffLinear`` (handles both standard LoRA and PiSSA)."""
    w.assert_padding_zero()
    a = w.lora_a.detach().to("cpu", torch.float32)
    b = w.lora_b.detach().to("cpu", torch.float32)
    delta = (a @ b) * float(w.scale)
    if getattr(w, "init_a0_master", None) is not None:
        a0 = w.init_a0_master.detach().to("cpu", torch.float32)
        b0 = w.init_b0_master.detach().to("cpu", torch.float32)
        delta = delta - (a0 @ b0) * float(w.scale)
    if getattr(w, "has_padding", False):
        if w.in_real < delta.shape[0]:
            delta[w.in_real:, :] = 0.0
        if w.out_real < delta.shape[1]:
            delta[:, w.out_real:] = 0.0
    return delta


def quantize_linear_uncalibrated(
    linear,
    weight_fp32: torch.Tensor,
    spec: dict,
    bits: Optional[float] = None,
    codebook: Optional[str] = None,
    seed: int = 0,
    device=None,
    apply_out_scales: Optional[bool] = None,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Quantize one merged ``[in_features, out_features]`` weight tensor for
    an MTP Linear using EXL3's calibration-free trellis encoder (or store as
    unquantized FP16 when ``bits == 16``).

    Returns ``(proxy_err, tensors)`` where ``tensors`` is keyed by full
    checkpoint tensor name (e.g. ``f"{linear.key}.trellis"``, ``.suh``, ...).
    """
    k = bits if bits is not None else spec["K"]
    bias = spec.get("bias")

    if k == 16:
        tensors = {f"{linear.key}.weight": weight_fp32.to(torch.float16).T.contiguous()}
        if bias is not None:
            tensors[f"{linear.key}.bias"] = bias.to(torch.float16).contiguous()
        return 0.0, tensors

    if codebook is None:
        use_mul1 = bool(spec.get("mul1", True))
        use_mcg = bool(spec.get("mcg", False)) and not use_mul1
    elif codebook == "mul1":
        use_mul1, use_mcg = True, False
    elif codebook == "mcg":
        use_mul1, use_mcg = False, True
    elif codebook == "3inst":
        use_mul1, use_mcg = False, False
    else:
        raise ValueError(f"codebook must be 'mul1', 'mcg', '3inst', or None, got {codebook!r}")

    from ..modules.quant.exl3_lib.quantize import quantize_exl3
    dev = torch.device(device if device is not None else backbone.linear_device(linear))
    if dev.type != "cuda":
        raise RuntimeError(
            f"EXL3 trellis quantization requires a CUDA device (got {dev} for "
            f"{linear.key}); pass bits=16 or a custom quantize_fn on CPU")
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    h_data = linear.init_H_data(False)
    quant_args = {
        "seed": int(seed),
        "K": int(k) if float(k).is_integer() else float(k),
        "devices": [dev_idx],
        "apply_out_scales": apply_out_scales,
        "key": linear.key,
    }
    if use_mul1:
        quant_args["mul1"] = True
    elif use_mcg:
        quant_args["mcg"] = True

    _, proxy_err, out_tensors = quantize_exl3(
        weight_fp32.float(),
        h_data,
        quant_args,
        return_weight_q=False,
    )
    tensors: dict[str, torch.Tensor] = {}
    for sub in ("su", "sv", "suh", "svh", "trellis", "mcg", "mul1"):
        t = out_tensors.get(sub)
        if t is not None:
            tensors[f"{linear.key}.{sub}"] = t.detach().cpu().contiguous()
    if bias is not None:
        tensors[f"{linear.key}.bias"] = bias.to(torch.float16).contiguous()
    return float(proxy_err if proxy_err is not None else 0.0), tensors


@dataclass
class MTPBakeState:
    """Clean host-RAM master state for drift-free repeated MTP bakes."""

    masters: dict[str, torch.Tensor] = field(default_factory=dict)
    base_masters: dict[str, torch.Tensor] = field(default_factory=dict)
    specs: dict[str, dict] = field(default_factory=dict)
    bake_count: int = 0
    history: list[dict] = field(default_factory=list)
    _orig_stc_map: Optional[dict[str, str]] = None

    def snapshot_if_needed(
        self,
        wrappers: Sequence,
        master_path: Optional[str] = None,
    ) -> None:
        """Capture clean fp32 host-RAM masters (and quantization specs) for
        every adapted MTP wrapper before its first bake. If ``master_path``
        exists on disk, loads saved cumulative masters from it so restarts
        continue without generational requantization drift."""
        loaded_masters: dict[str, torch.Tensor] = {}
        if master_path and os.path.isfile(master_path) and not self.masters:
            from safetensors.torch import load_file
            loaded_masters = load_file(master_path, device="cpu")
        for w in wrappers:
            if w.r <= 0:
                continue
            key = w.key
            if key not in self.specs:
                self.specs[key] = _linear_spec(w.linear)
            if key not in self.base_masters:
                base_w = w.linear.inner.get_weight_tensor().detach().to("cpu", torch.float32).clone()
                self.base_masters[key] = base_w
            if key not in self.masters:
                if key in loaded_masters:
                    self.masters[key] = loaded_masters[key].to("cpu", torch.float32).clone()
                else:
                    self.masters[key] = self.base_masters[key].clone()


def _reload_mtp_modules(
    mtp_model,
    baked_tensors: dict[str, torch.Tensor],
    overlay_path: Optional[str] = None,
    reload_fn: Optional[Callable] = None,
) -> None:
    """Hot-swap ``mtp_model``'s weights in VRAM and rebuild all C++ ``BC_*``
    handles via the modules' own unload/load lifecycle (mirroring
    ``ModelParker``).

    When ``overlay_path`` is provided, registers it permanently on
    ``mtp_model.config.stc`` via :func:`load_baked_mtp` and reloads from disk
    (OS page cache makes this a RAM->VRAM copy). When ``overlay_path`` is None
    (in-memory bake), feeds ``baked_tensors`` through ``stc.set_new_tensors``.
    """
    if reload_fn is not None:
        reload_fn(mtp_model, baked_tensors, overlay_path)
        return

    config = getattr(mtp_model, "config", None)
    stc = getattr(config, "stc", None) if config is not None else None
    if stc is None or not hasattr(stc, "set_new_tensors"):
        raise RuntimeError(
            "mtp_model has no SafetensorsCollection (config.stc) for reload; "
            "pass a custom reload_fn for stub/non-EXL3 models")

    assert not getattr(mtp_model, "loaded_tp", False), \
        "cannot hot-swap a tensor-parallel-loaded MTP model"

    # Record every device-resident top-level module and unload it so old VRAM
    # trellises and C++ BC_* handles are released cleanly before reload.
    homes = []
    for module in mtp_model.modules:
        device = getattr(module, "device", None)
        if device is None:
            continue
        homes.append((module, device))
        module.unload()
    if homes:
        _free_mem()

    base_keys = _base_linear_keys(list(baked_tensors.keys()))
    removed_map = None
    used_new_tensors = False
    try:
        if overlay_path is not None:
            load_baked_mtp(config, overlay_path)
        else:
            removed_map = _strip_linear_keys_from_stc(stc, base_keys)
            stc.set_new_tensors(baked_tensors)
            used_new_tensors = True

        for module, device in homes:
            defer = (not used_new_tensors) and module.can_defer_load()
            if defer:
                stc.begin_deferred_load()
            try:
                module.load(device)
            except Exception:
                if defer:
                    stc.abort_deferred_load()
                raise
            if defer:
                stc.end_deferred_load()
        stc.close()
    finally:
        if used_new_tensors:
            stc.set_new_tensors(None)
        if removed_map:
            stc.tensor_file_map.update(removed_map)
            stc.__dict__.pop("_get_tensor_file_map_trie", None)

    try:
        from ..util.tensor import g_tensor_cache
        g_tensor_cache.drop_all()
    except ImportError:
        pass
    _free_mem()


def _reset_mtp_adapters_and_opt(net, opt, adapted_wrappers: Sequence) -> None:
    """Refresh DiffLinear frozen-base caches, reset adapted MTP LoRAs to
    zero-delta, clear MTP runtime LoRA slots (zero serving overhead!), and
    drop stale optimizer state for the reset parameters."""
    for w in getattr(net, "_mtp_wrappers", []):
        if hasattr(w, "refresh_frozen_base"):
            w.refresh_frozen_base()

    for w in adapted_wrappers:
        with torch.no_grad():
            init_lora_a_(w.lora_a, w.in_features)
            w.lora_b.zero_()
            w.zero_padding_()
            w.init_a0 = None
            w.init_b0 = None
            w.init_a0_master = None
            w.init_b0_master = None
        backbone.clear_runtime_lora(w.linear, net)
        if opt is not None:
            opt.state.pop(w.lora_a, None)
            opt.state.pop(w.lora_b, None)


def _collect_all_mtp_tensors(mtp_model, overrides: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Collect every tensor of ``mtp_model`` with ``overrides`` taking
    precedence (for ``include_unadapted=True`` self-contained MTP dumps)."""
    out: dict[str, torch.Tensor] = {}
    override_bases = _base_linear_keys(list(overrides.keys()))
    for module in mtp_model.modules:
        for k, v in module.get_tensors().items():
            # Skip old storage keys belonging to overridden linears.
            base_match = False
            for suf in _ALL_LINEAR_SUBKEYS:
                if k.endswith(suf) and k[:-len(suf)] in override_bases:
                    base_match = True
                    break
            if not base_match:
                out[k] = v.detach().cpu().contiguous()
    out.update(overrides)
    return out


def bake_mtp(
    net,
    mtp_model,
    state: MTPBakeState,
    *,
    opt=None,
    out_path: Optional[str] = None,
    master_path: Optional[str] = None,
    bits: Optional[float] = None,
    codebook: Optional[str] = None,
    apply_out_scales: Optional[bool] = None,
    include_unadapted: bool = False,
    save_master: bool = True,
    seed: int = 0,
    quantize_fn: Optional[Callable] = None,
    reload_fn: Optional[Callable] = None,
    step: int = 0,
    samples_seen: int = 0,
) -> dict:
    """Merge trained MTP LoRA deltas into clean fp32 host-RAM masters,
    quantize them with EXL3's calibration-free trellis encoder, atomically
    write ``out_path`` (if provided), hot-swap ``mtp_model`` in VRAM, refresh
    ``net``'s frozen-base closures, and reset MTP LoRA weights + optimizer
    state.

    Transactional: all deltas and quantized tensors are computed BEFORE
    ``mtp_model``, ``state.masters``, or LoRA parameters are mutated, so a
    failure (e.g. OOM) leaves serving and training state intact.

    Parameters
    ----------
    net:
        ``NativeLlamaQLoRA`` instance with an attached MTP head.
    mtp_model:
        The loaded MTP ``Model`` component (``component="mtp"``).
    state:
        :class:`MTPBakeState` holding the clean host-RAM masters across bakes.
    opt:
        Optional optimizer whose per-parameter state for reset MTP LoRA
        parameters is cleared after a successful bake.
    out_path:
        Optional path to write the standalone ``mtp.safetensors`` overlay
        atomically. When given and ``save_master=True``, also writes
        ``mtp_master.safetensors`` (unless ``master_path`` overrides the path)
        and ``mtp_bake_meta.json`` beside it.
    bits:
        Override quantization bitrate (1-8, half-rates with ``mul1``, or 16
        for unquantized FP16). ``None`` preserves each linear's original rate.
    codebook:
        ``"mul1"`` | ``"mcg"`` | ``"3inst"`` | ``None`` (preserve original).
    include_unadapted:
        If True, write all tensors of ``mtp_model`` into ``out_path``; if False
        (default), write only the baked adapted linears as a lightweight
        overlay.
    quantize_fn:
        Optional test/custom hook ``(linear, weight_fp32, bits, spec) ->
        (proxy_err, tensors_dict)`` bypassing CUDA EXL3 quantization.
    reload_fn:
        Optional test/custom hook ``(mtp_model, baked_tensors, overlay_path)``
        bypassing ``SafetensorsCollection`` unload/reload.
    """
    mtp_wrappers = list(getattr(net, "_mtp_wrappers", []))
    adapted = [w for w in mtp_wrappers if w.r > 0]
    if not adapted:
        raise ValueError("bake_mtp: no adapted MTP linears to bake (train_mtp=False?)")

    if master_path is None and out_path is not None and save_master:
        master_path = os.path.join(
            os.path.dirname(os.path.abspath(out_path)), "mtp_master.safetensors")

    t0 = time.time()
    state.snapshot_if_needed(adapted, master_path=master_path)

    # Phase 1 (pure / non-destructive): compute updated masters and quantize
    # every adapted linear before touching live model or adapter state.
    proposed_masters: dict[str, torch.Tensor] = {}
    baked_tensors: dict[str, torch.Tensor] = {}
    proxy_errs: dict[str, float] = {}
    delta_norms: dict[str, float] = {}

    for idx, w in enumerate(adapted):
        delta = _wrapper_delta_cpu(w)
        delta_norms[w.key] = float(delta.norm().item())
        w_new = state.masters[w.key] + delta
        proposed_masters[w.key] = w_new
        spec = state.specs[w.key]
        if quantize_fn is not None:
            eff_bits = bits if bits is not None else spec["K"]
            perr, tensors = quantize_fn(w.linear, w_new, eff_bits, spec)
        else:
            perr, tensors = quantize_linear_uncalibrated(
                w.linear, w_new, spec,
                bits=bits, codebook=codebook, seed=seed + idx,
                apply_out_scales=apply_out_scales,
            )
        proxy_errs[w.key] = float(perr)
        baked_tensors.update(tensors)

    # Release EXL3 quantizer temp buffers before reloading MTP weights.
    if quantize_fn is None:
        try:
            from ..modules.quant.exl3_lib.quantize import get_temp_buffers
            get_temp_buffers.cache_clear()
        except Exception:
            pass

    # Phase 2: write overlay + clean master atomically (if out_path given).
    tensors_to_save = (_collect_all_mtp_tensors(mtp_model, baked_tensors)
                       if (out_path is not None and include_unadapted)
                       else baked_tensors)
    if out_path is not None:
        _atomic_save_safetensors(tensors_to_save, out_path)
        if save_master and master_path is not None:
            _atomic_save_safetensors(proposed_masters, master_path)

    # Snapshot original stc.tensor_file_map entries for MTP keys before the
    # first overlay modifies them, so rollback_mtp(overlay_path=None) can
    # restore bit-exact base checkpoint weights without re-quantizing.
    stc = getattr(getattr(mtp_model, "config", None), "stc", None)
    if state._orig_stc_map is None and stc is not None and isinstance(
            getattr(stc, "tensor_file_map", None), dict):
        base_keys = {w.key for w in adapted}
        state._orig_stc_map = {
            k: v for k, v in stc.tensor_file_map.items()
            if any(k == b + s for b in base_keys for s in _ALL_LINEAR_SUBKEYS)
        }

    # Phase 3: hot-swap mtp_model in VRAM (rebuilds all BC_* handles).
    _reload_mtp_modules(
        mtp_model,
        baked_tensors,
        overlay_path=out_path,
        reload_fn=reload_fn,
    )

    # Phase 4: commit masters, refresh DiffLinear caches, reset LoRA + opt.
    state.masters.update(proposed_masters)
    state.bake_count += 1
    _reset_mtp_adapters_and_opt(net, opt, adapted)

    duration = time.time() - t0
    record = {
        "bake_id": state.bake_count,
        "path": out_path,
        "master_path": master_path if (out_path is not None and save_master) else None,
        "step": int(step),
        "samples_seen": int(samples_seen),
        "num_linears": len(adapted),
        "bits": bits,
        "proxy_errs": proxy_errs,
        "delta_norms": delta_norms,
        "duration_s": duration,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    state.history.append(record)

    if out_path is not None:
        meta_path = os.path.join(
            os.path.dirname(os.path.abspath(out_path)), "mtp_bake_meta.json")
        tmp_meta = f"{meta_path}.tmp.{os.getpid()}"
        with open(tmp_meta, "w", encoding="utf8") as f:
            json.dump(record, f, indent=2)
        os.replace(tmp_meta, meta_path)

    return record


def rollback_mtp(
    net,
    mtp_model,
    state: MTPBakeState,
    *,
    opt=None,
    overlay_path: Optional[str] = None,
    master_path: Optional[str] = None,
    bits: Optional[float] = None,
    codebook: Optional[str] = None,
    quantize_fn: Optional[Callable] = None,
    reload_fn: Optional[Callable] = None,
) -> dict:
    """Roll back ``mtp_model`` to a previously baked ``overlay_path`` (or to
    the original unbaked ``state.base_masters`` when ``overlay_path is None``),
    resetting MTP LoRA weights, optimizer state, and runtime LoRA slots."""
    mtp_wrappers = list(getattr(net, "_mtp_wrappers", []))
    adapted = [w for w in mtp_wrappers if w.r > 0]
    if not adapted:
        raise ValueError("rollback_mtp: no adapted MTP linears")

    if overlay_path is not None:
        if not os.path.isfile(overlay_path):
            raise FileNotFoundError(f"rollback_mtp: overlay not found: {overlay_path}")
        from safetensors.torch import load_file
        baked_tensors = load_file(overlay_path, device="cpu")
        _reload_mtp_modules(
            mtp_model,
            baked_tensors,
            overlay_path=overlay_path,
            reload_fn=reload_fn,
        )
        # Restore master weights: from master_path if present, else re-dequantize
        # from the rolled-back model so future bakes build on the rolled-back state.
        if master_path and os.path.isfile(master_path):
            loaded = load_file(master_path, device="cpu")
            for w in adapted:
                if w.key in loaded:
                    state.masters[w.key] = loaded[w.key].to("cpu", torch.float32).clone()
        else:
            for w in adapted:
                state.masters[w.key] = (
                    w.linear.inner.get_weight_tensor().detach().to("cpu", torch.float32).clone()
                )
        _reset_mtp_adapters_and_opt(net, opt, adapted)
        return {"rolled_back_to": overlay_path, "num_linears": len(adapted)}

    # Revert to original unbaked base weights.
    if not state.base_masters:
        raise ValueError(
            "rollback_mtp: no base snapshot exists yet (bake_mtp has not run)")
    stc = getattr(getattr(mtp_model, "config", None), "stc", None)
    if reload_fn is None and state._orig_stc_map and stc is not None and hasattr(stc, "set_new_tensors"):
        # Bit-exact reload from the original base checkpoint shards.
        _strip_linear_keys_from_stc(stc, {w.key for w in adapted})
        stc.tensor_file_map.update(state._orig_stc_map)
        stc.__dict__.pop("_get_tensor_file_map_trie", None)
        homes = []
        for module in mtp_model.modules:
            device = getattr(module, "device", None)
            if device is None:
                continue
            homes.append((module, device))
            module.unload()
        if homes:
            _free_mem()
        for module, device in homes:
            defer = module.can_defer_load()
            if defer:
                stc.begin_deferred_load()
            try:
                module.load(device)
            except Exception:
                if defer:
                    stc.abort_deferred_load()
                raise
            if defer:
                stc.end_deferred_load()
        stc.close()
        try:
            from ..util.tensor import g_tensor_cache
            g_tensor_cache.drop_all()
        except ImportError:
            pass
        _free_mem()
    else:
        baked_tensors: dict[str, torch.Tensor] = {}
        for idx, w in enumerate(adapted):
            w_base = state.base_masters[w.key]
            spec = state.specs[w.key]
            if quantize_fn is not None:
                eff_bits = bits if bits is not None else spec["K"]
                _, tensors = quantize_fn(w.linear, w_base, eff_bits, spec)
            else:
                _, tensors = quantize_linear_uncalibrated(
                    w.linear, w_base, spec,
                    bits=bits, codebook=codebook, seed=idx,
                )
            baked_tensors.update(tensors)
        _reload_mtp_modules(
            mtp_model,
            baked_tensors,
            overlay_path=None,
            reload_fn=reload_fn,
        )
    for w in adapted:
        state.masters[w.key] = state.base_masters[w.key].clone()
    _reset_mtp_adapters_and_opt(net, opt, adapted)
    return {"rolled_back_to": "base", "num_linears": len(adapted)}
