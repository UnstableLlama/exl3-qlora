"""Nonfinite loss & gradient guard for QLoRA trainers and RealtimeQLoRA (R2-04).

A single NaN/Inf gradient poisons Adam's first and second moments permanently on
the very first ``opt.step()``. Every training loop must therefore verify that:

  1. the step loss is finite (skipping ``backward()`` on nonfinite loss),
  2. all trainable parameter gradients — including CPU-offloaded embed/head
     parameters managed by ``torchao.optim.CPUOffloadOptimizer`` — are finite,
  3. ``torch.nn.utils.clip_grad_norm_(..., error_if_nonfinite=True)`` succeeds
     as the final backstop before any ``opt.step()`` or ``sched.step()``.

When a step is rejected, callers zero all gradients (and drain/clear any
``CPUOffloadOptimizer.queue`` via :func:`clear_offload_grads` so a skipped
step's async D2H host gradients cannot be stepped on a later iteration).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch


def grads_are_finite(params: Iterable[torch.nn.Parameter]) -> bool:
    """Return True iff every present ``p.grad`` in ``params`` is finite.

    Batches checks per device to pay at most one host synchronization per device.
    """
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for p in params:
        g = getattr(p, "grad", None)
        if g is not None:
            by_dev.setdefault(g.device, []).append(g)
    for grads in by_dev.values():
        flags = [torch.isfinite(g).all() for g in grads]
        if not bool(torch.stack(flags).all().item()):
            return False
    return True


def offload_grads_are_finite(offload_opt) -> bool:
    """Return True iff every gradient owned by ``offload_opt`` is finite.

    Supports both ``torchao.optim.CPUOffloadOptimizer`` (checking retained
    on-device ``d_opt`` params, resident ``p_device.grad``, and queued async
    D2H ``p_host.grad`` after synchronizing its event) and generic optimizer
    objects exposing ``param_groups``.
    """
    if offload_opt is None:
        return True

    param_d2h = getattr(offload_opt, "param_d2h_map", None)
    if param_d2h is not None:
        d_opt = getattr(offload_opt, "d_opt", None)
        if d_opt is not None:
            d_params = [p for g in d_opt.param_groups for p in g["params"]]
            if not grads_are_finite(d_params):
                return False
        queue = getattr(offload_opt, "queue", None) or {}
        for p_dev, p_host in param_d2h.items():
            if p_dev.grad is not None:
                if not bool(torch.isfinite(p_dev.grad).all().item()):
                    return False
            elif p_dev in queue:
                ev = queue[p_dev]
                if ev is not None:
                    ev.synchronize()
                if p_host.grad is not None and not bool(
                    torch.isfinite(p_host.grad).all().item()
                ):
                    return False
        return True

    param_groups = getattr(offload_opt, "param_groups", None)
    if param_groups is not None:
        return grads_are_finite(p for g in param_groups for p in g["params"])
    return True


def clear_offload_grads(offload_opt) -> None:
    """Safely discard all pending gradients on ``offload_opt``.

    ``CPUOffloadOptimizer.zero_grad`` clears device grads only and leaves
    ``self.queue`` populated; when skipping an optimizer step we must wait for
    in-flight D2H transfers and clear ``queue`` so poisoned host grads cannot
    be applied on a subsequent step.
    """
    if offload_opt is None:
        return
    queue = getattr(offload_opt, "queue", None)
    if queue:
        for ev in queue.values():
            if ev is not None:
                ev.synchronize()
        queue.clear()
    offload_opt.zero_grad(set_to_none=True)


def clip_grad_norm_if_finite(
    clip_params: Iterable[torch.nn.Parameter],
    max_grad_norm: float | None,
    *,
    extra_params: Iterable[torch.nn.Parameter] | None = None,
    offload_opt=None,
    loss_finite: bool = True,
) -> tuple[bool, float]:
    """Verify loss & all grads are finite, then clip ``clip_params``.

    Returns ``(is_finite, grad_norm)``. When ``is_finite`` is False the caller
    must skip ``opt.step()`` / ``sched.step()`` and zero all gradients.
    """
    if not loss_finite:
        return False, float("nan")
    if extra_params is not None and not grads_are_finite(extra_params):
        return False, float("nan")
    if not offload_grads_are_finite(offload_opt):
        return False, float("nan")

    params = list(clip_params)
    if not params:
        return True, 0.0

    max_norm = float(max_grad_norm) if max_grad_norm else float("inf")
    try:
        gnorm = float(
            torch.nn.utils.clip_grad_norm_(
                params, max_norm, error_if_nonfinite=True
            ).item()
        )
    except RuntimeError as e:
        if "non-finite" in str(e).lower():
            return False, float("nan")
        raise
    if not math.isfinite(gnorm):
        return False, gnorm
    return True, gnorm
