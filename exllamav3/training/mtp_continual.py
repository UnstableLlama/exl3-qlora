"""
Drop-in continual MTP optimization controller: tail-window cropping for long
(50k+) sessions, host-RAM bounded replay ring buffer with rejection-aware
prioritization, and an acceptance-rate watchdog with automatic rollback.

Minimal consumer wiring (e.g. TabbyAPI or ``realtime_chat.py``)
---------------------------------------------------------------
Wrap an existing MTP-enabled :class:`RealtimeQLoRA`::

    cmtp = ContinualMTP(rt, ContinualMTPConfig(
        max_buffer_bytes=256 * 1024 * 1024,
        max_window_tokens=2048,
        bake_every_steps=16,
    ))

    # 1. After each completed generation (non-blocking, host RAM only):
    cmtp.record_turn(
        input_ids=full_ids,             # may be 50k+ tokens -- tail-cropped automatically
        labels=assistant_only_labels,   # -100 on prompt, token id on assistant tokens
        trunk_hidden=cached_h,          # optional [T, d] fp16 from serving (skips trunk!)
        topk_ids=topk_ids,              # optional [T, K] for KL distillation
        topk_logprobs=topk_logprobs,    # optional [T, K]
        accepted=n_accepted,            # optional speculative-decode stats
        drafted=n_drafted,
    )

    # 2. Whenever the GPU is idle:
    cmtp.step_idle()                    # trains + periodically bakes + auto-rollbacks

Why tail-window cropping works at 50k+ context
----------------------------------------------
In a 50k-token agentic session, the trunk has *already* attended over all 50k
tokens to produce each position's final-norm state ``trunk_hidden[i]``. Slicing
just the last ``max_window_tokens`` (default 2048) ending at the assistant's
reply preserves the full-50k trunk representation at every token while keeping
both host-RAM buffering (~16 MB/turn at d=4096) and 1-block MTP training VRAM
strictly O(2k-4k).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Optional, Sequence

import torch

from .fused_ce import IGNORE_INDEX


@dataclass
class ContinualMTPConfig:
    """Configuration for :class:`ContinualMTP`."""

    # -- host-RAM ring buffer & long-context windowing --
    max_buffer_bytes: int = 256 * 1024 * 1024   # 256 MiB host-RAM cap
    max_buffer_turns: int = 256                 # hard cap on buffered turns
    max_window_tokens: int = 2048               # tail-crop long (50k+) sessions
    capture_topk: int = 0                       # when attached to Generator:
                                                # capture top-K target logits
                                                # per assistant token for KL
                                                # distillation (0 = hard CE)
    min_assistant_tokens: int = 4               # skip tiny/aborted replies
                                                # from Generator capture

    # -- idle training & replay sampling --
    train_batch_turns: int = 8                  # turns drawn per idle burst
    recent_fraction: float = 0.5                # fraction of recent vs replay
    min_new_turns_to_train: int = 2             # wait for at least N new turns
    low_accept_weight: float = 2.0              # replay priority boost for
                                                # low-acceptance turns

    # -- periodic ReLoRA-style EXL3 baking --
    bake_every_steps: int = 16                  # optimizer steps between auto-
                                                # bakes in step_idle(); 0 = off
    bake_bits: Optional[float] = None           # None = preserve original rate
    bake_codebook: Optional[str] = None         # None = preserve original
    bake_include_unadapted: bool = False
    bake_save_master: bool = True

    # -- acceptance-rate watchdog & auto-rollback --
    watchdog_window: int = 20                   # rolling turns for baseline
    watchdog_min_turns: int = 8                 # post-bake turns before judging
    watchdog_max_drop: float = 0.05             # rollback if acceptance drops
                                                # > 5 percentage points
    auto_rollback: bool = True

    seed: int = 0

    def __post_init__(self):
        if self.max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes must be > 0")
        if self.max_buffer_turns <= 0:
            raise ValueError("max_buffer_turns must be > 0")
        if self.max_window_tokens < 2:
            raise ValueError("max_window_tokens must be >= 2")
        if not (0.0 <= self.recent_fraction <= 1.0):
            raise ValueError("recent_fraction must be in [0, 1]")
        if self.train_batch_turns <= 0:
            raise ValueError("train_batch_turns must be > 0")
        if self.watchdog_max_drop < 0.0:
            raise ValueError("watchdog_max_drop must be >= 0")
        if self.capture_topk < 0:
            raise ValueError("capture_topk must be >= 0")
        if self.min_assistant_tokens < 1:
            raise ValueError("min_assistant_tokens must be >= 1")


def tail_window_crop(
    input_ids: Sequence[int],
    labels: Sequence[int],
    max_window_tokens: int,
    *,
    trunk_hidden: Optional[torch.Tensor] = None,
    topk_ids: Optional[torch.Tensor] = None,
    topk_logprobs: Optional[torch.Tensor] = None,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[list[int], list[int], Optional[torch.Tensor],
           Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Slice a potentially huge (50k+) turn down to a tail window of at most
    ``max_window_tokens`` tokens ending at the last supervised position.

    Tensors are moved to CPU in compact storage dtypes (``trunk_hidden`` fp16,
    ``topk_ids`` int32, ``topk_logprobs`` fp16) so the host-RAM ring buffer
    stays small. If the sequence is cropped (``start > 0``), ``labels[0]`` is
    forced to ``ignore_index`` because position 0 has no in-window predecessor.
    """
    ids = list(input_ids)
    lbl = list(labels)
    if len(ids) != len(lbl):
        raise ValueError(f"labels length ({len(lbl)}) must match input_ids ({len(ids)})")
    n = len(ids)
    if n == 0:
        return ids, lbl, None, None, None

    if trunk_hidden is not None:
        th = torch.as_tensor(trunk_hidden).detach()
        if th.dim() == 3 and th.shape[0] == 1:
            th = th[0]
        if th.dim() != 2 or th.shape[0] < n:
            raise ValueError(
                f"trunk_hidden must be [T, d] with T >= {n}, got {tuple(th.shape)}")
    else:
        th = None

    if (topk_ids is None) != (topk_logprobs is None):
        raise ValueError("topk_ids and topk_logprobs must be provided together")
    if topk_ids is not None:
        ti = torch.as_tensor(topk_ids).detach()
        tl = torch.as_tensor(topk_logprobs).detach()
        if ti.dim() == 3 and ti.shape[0] == 1:
            ti = ti[0]
        if tl.dim() == 3 and tl.shape[0] == 1:
            tl = tl[0]
        if ti.dim() != 2 or tl.shape != ti.shape or ti.shape[0] < n or ti.shape[1] < 1:
            raise ValueError(
                f"topk_ids/topk_logprobs must be matching [T, K] with T >= {n}, "
                f"got {tuple(ti.shape)} / {tuple(tl.shape)}")
    else:
        ti = tl = None

    # End the window at the last supervised token so trailing masked padding
    # never crowds out real assistant tokens.
    end = n
    if n > max_window_tokens:
        sup_positions = [i for i, v in enumerate(lbl) if v != ignore_index]
        if sup_positions:
            end = sup_positions[-1] + 1
        start = max(0, end - max_window_tokens)
    else:
        start = 0

    ids = ids[start:end]
    lbl = lbl[start:end]
    if start > 0 and lbl:
        lbl[0] = ignore_index

    if th is not None:
        th = th[start:end].to("cpu", torch.float16).contiguous()
    if ti is not None:
        ti = ti[start:end].to("cpu", torch.int32).contiguous()
        tl = tl[start:end].to("cpu", torch.float16).contiguous()

    return ids, lbl, th, ti, tl


@dataclass
class _BufferedTurn:
    turn_id: int
    sample: dict
    nbytes: int
    accept_rate: Optional[float] = None
    times_trained: int = 0


def _sample_nbytes(sample: dict) -> int:
    total = 0
    if "input_ids" in sample:
        total += len(sample["input_ids"]) * 16   # ids + labels python ints approx
    for k in ("trunk_hidden", "topk_ids", "topk_logprobs"):
        t = sample.get(k)
        if torch.is_tensor(t):
            total += t.numel() * t.element_size()
    if "messages" in sample:
        total += sum(len(str(m)) for m in sample["messages"])
    return max(total, 64)


class ContinualMTPBuffer:
    """Host-RAM byte-bounded ring buffer of recent turns with rejection-aware
    replay sampling."""

    def __init__(
        self,
        max_bytes: int = 256 * 1024 * 1024,
        max_turns: int = 256,
        low_accept_weight: float = 2.0,
        seed: int = 0,
    ):
        self.max_bytes = int(max_bytes)
        self.max_turns = int(max_turns)
        self.low_accept_weight = float(low_accept_weight)
        self._rng = random.Random(seed)
        self._items: deque[_BufferedTurn] = deque()
        self._bytes = 0
        self._next_id = 1
        self._untrained_new = 0

    @property
    def num_turns(self) -> int:
        return len(self._items)

    @property
    def total_bytes(self) -> int:
        return self._bytes

    @property
    def untrained_new(self) -> int:
        return self._untrained_new

    def add(self, sample: dict, accept_rate: Optional[float] = None) -> int:
        nb = _sample_nbytes(sample)
        item = _BufferedTurn(
            turn_id=self._next_id,
            sample=sample,
            nbytes=nb,
            accept_rate=accept_rate,
        )
        self._next_id += 1
        self._items.append(item)
        self._bytes += nb
        self._untrained_new += 1
        self._evict()
        return item.turn_id

    def _evict(self) -> None:
        # Always keep at least the single newest turn even if it exceeds max_bytes.
        while len(self._items) > 1 and (
            len(self._items) > self.max_turns or self._bytes > self.max_bytes
        ):
            old = self._items.popleft()
            self._bytes -= old.nbytes
            if old.times_trained == 0 and self._untrained_new > 0:
                self._untrained_new -= 1

    def sample_batch(
        self,
        n: int,
        recent_fraction: float = 0.5,
    ) -> list[dict]:
        """Draw up to ``n`` unique turns: a mix of the freshest (preferring
        untrained) turns plus rejection-weighted replay turns from earlier in
        the buffer."""
        if not self._items or n <= 0:
            return []
        items = list(self._items)
        k = min(n, len(items))
        n_recent = max(1, int(round(k * recent_fraction))) if recent_fraction > 0 else 0
        n_recent = min(n_recent, k)

        # Prefer newest turns (especially ones never trained yet).
        untrained = [it for it in reversed(items) if it.times_trained == 0]
        picked: list[_BufferedTurn] = []
        picked_ids: set[int] = set()
        for it in untrained:
            if len(picked) >= n_recent:
                break
            picked.append(it)
            picked_ids.add(it.turn_id)
        if len(picked) < n_recent:
            for it in reversed(items):
                if len(picked) >= n_recent:
                    break
                if it.turn_id not in picked_ids:
                    picked.append(it)
                    picked_ids.add(it.turn_id)

        # Fill remaining slots from replay pool, prioritizing low-acceptance turns.
        n_replay = k - len(picked)
        if n_replay > 0:
            pool = [it for it in items if it.turn_id not in picked_ids]
            weights = [self._replay_weight(it) for it in pool]
            for _ in range(min(n_replay, len(pool))):
                total_w = sum(weights)
                if total_w <= 0:
                    idx = self._rng.randrange(len(pool))
                else:
                    r = self._rng.random() * total_w
                    acc = 0.0
                    idx = len(pool) - 1
                    for j, w in enumerate(weights):
                        acc += w
                        if acc >= r:
                            idx = j
                            break
                chosen = pool.pop(idx)
                weights.pop(idx)
                picked.append(chosen)
                picked_ids.add(chosen.turn_id)

        for it in picked:
            if it.times_trained == 0 and self._untrained_new > 0:
                self._untrained_new -= 1
            it.times_trained += 1
        return [it.sample for it in picked]

    def _replay_weight(self, item: _BufferedTurn) -> float:
        # Base weight 1.0, boosted up to (1 + low_accept_weight) as accept_rate -> 0.
        if item.accept_rate is None:
            return 1.0
        miss = max(0.0, min(1.0, 1.0 - float(item.accept_rate)))
        return 1.0 + self.low_accept_weight * miss


class MTPAcceptanceWatchdog:
    """Tracks rolling speculative-decoding acceptance rate across bakes and
    flags regressions for automatic rollback."""

    def __init__(
        self,
        window: int = 20,
        min_turns: int = 8,
        max_drop: float = 0.05,
    ):
        self.window = int(window)
        self.min_turns = int(min_turns)
        self.max_drop = float(max_drop)
        self._rolling: deque[tuple[int, int]] = deque(maxlen=self.window)
        self._post_bake: list[tuple[int, int]] = []
        self.baseline_rate: Optional[float] = None
        self.rollback_target: Optional[str] = None     # overlay path or "base"
        self._armed: bool = False

    @staticmethod
    def _rate(pairs: Sequence[tuple[int, int]]) -> Optional[float]:
        drafted = sum(d for _, d in pairs)
        if drafted <= 0:
            return None
        return sum(a for a, _ in pairs) / drafted

    def record(self, accepted: int, drafted: int) -> Optional[float]:
        if drafted <= 0:
            return None
        a = max(0, min(int(accepted), int(drafted)))
        d = int(drafted)
        self._rolling.append((a, d))
        if self._armed:
            self._post_bake.append((a, d))
        return a / d

    def rolling_rate(self) -> Optional[float]:
        return self._rate(self._rolling)

    def post_bake_rate(self) -> Optional[float]:
        return self._rate(self._post_bake)

    def on_bake(
        self,
        prev_overlay_path: Optional[str],
    ) -> None:
        """Arm post-bake regression monitoring against the pre-bake rolling
        baseline. ``prev_overlay_path=None`` means rollback targets ``"base"``."""
        self.baseline_rate = self.rolling_rate()
        self.rollback_target = prev_overlay_path if prev_overlay_path is not None else "base"
        self._post_bake = []
        self._armed = self.baseline_rate is not None

    def should_rollback(self) -> bool:
        if not self._armed or self.baseline_rate is None:
            return False
        if len(self._post_bake) < self.min_turns:
            return False
        cur = self.post_bake_rate()
        if cur is None:
            return False
        return cur < (self.baseline_rate - self.max_drop)

    def on_rollback(self) -> None:
        self._armed = False
        self._post_bake = []
        self._rolling.clear()

    def stats(self) -> dict:
        return {
            "rolling_rate": self.rolling_rate(),
            "rolling_turns": len(self._rolling),
            "armed": self._armed,
            "baseline_rate": self.baseline_rate,
            "post_bake_rate": self.post_bake_rate(),
            "post_bake_turns": len(self._post_bake),
            "rollback_target": self.rollback_target,
            "should_rollback": self.should_rollback(),
        }


class _InFlightCapture:
    """Bounded host-RAM capture buffer for one active Generator Job.

    Retains only the trailing ``max_window_tokens`` of ``(token_id, label,
    trunk_hidden[, topk_ids, topk_logprobs])`` so even a 50k-token in-flight
    job uses only O(max_window_tokens) host RAM.
    """

    def __init__(self, max_window_tokens: int, capture_topk: int):
        self.max_window = int(max_window_tokens)
        self.capture_topk = int(capture_topk)
        self.ids: list[int] = []
        self.labels: list[int] = []
        self.hiddens: list[torch.Tensor] = []        # CPU fp16 [L, d] chunks
        self.topk_ids: list[torch.Tensor] = []       # CPU int32 [L, K] chunks
        self.topk_lp: list[torch.Tensor] = []        # CPU fp16 [L, K] chunks
        self.pending_topk: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.n_assistant: int = 0
        self.hidden_dim: Optional[int] = None

    def _trim(self) -> None:
        excess = len(self.ids) - self.max_window
        if excess <= 0:
            return
        self.ids = self.ids[excess:]
        self.labels = self.labels[excess:]
        if self.labels:
            self.labels[0] = IGNORE_INDEX
        self.hiddens = self._drop_leading(self.hiddens, excess)
        if self.capture_topk > 0:
            self.topk_ids = self._drop_leading(self.topk_ids, excess)
            self.topk_lp = self._drop_leading(self.topk_lp, excess)

    @staticmethod
    def _drop_leading(chunks: list[torch.Tensor], n: int) -> list[torch.Tensor]:
        rem = n
        out: list[torch.Tensor] = []
        for c in chunks:
            if rem <= 0:
                out.append(c)
            elif c.shape[0] <= rem:
                rem -= c.shape[0]
            else:
                out.append(c[rem:].contiguous())
                rem = 0
        return out

    def append_prefill(self, ids: torch.Tensor, hidden: torch.Tensor) -> None:
        n = int(ids.shape[0])
        if n <= 0:
            return
        h_cpu = hidden.detach().to("cpu", torch.float16).contiguous()
        self.hidden_dim = int(h_cpu.shape[-1])
        # Keep only the tail that can fit in max_window even during huge prefills.
        if n > self.max_window:
            ids = ids[-self.max_window:]
            h_cpu = h_cpu[-self.max_window:].contiguous()
            n = self.max_window
        self.ids.extend(int(x) for x in ids.detach().cpu().tolist())
        self.labels.extend([IGNORE_INDEX] * n)
        self.hiddens.append(h_cpu)
        if self.capture_topk > 0:
            k = self.capture_topk
            self.topk_ids.append(torch.zeros((n, k), dtype=torch.int32))
            self.topk_lp.append(torch.zeros((n, k), dtype=torch.float16))
        self._trim()

    def append_decode(
        self,
        step_ids: torch.Tensor,
        step_hidden: torch.Tensor,
        step_logits: Optional[torch.Tensor],
        final_token: Optional[int] = None,
    ) -> None:
        """Align one ``iterate_gen`` verification step.

        ``step_ids`` (``[A]``) were fed into the trunk producing ``step_hidden``
        (``[A, d]``) and ``step_logits`` (``[A, V]``).
          * ``step_ids[0]`` is either the final prompt token (first decode step,
            masked) or the bonus token emitted at the end of the previous decode
            step (supervised, with ``pending_topk`` from the previous step).
          * ``step_ids[1..A-1]`` are accepted draft tokens (all supervised),
            each predicted by ``step_logits[0..A-2]``.
          * ``step_logits[A-1]`` predicted the newly sampled bonus token; its
            top-K is held in ``pending_topk`` for the next decode step (or
            appended with ``final_token`` + a zero-hidden sentinel on EOS,
            since shifted CE/MTP never reads the last position's hidden state).
        """
        a = int(step_ids.shape[0])
        if a <= 0:
            return
        ids_list = [int(x) for x in step_ids.detach().cpu().tolist()]
        h_cpu = step_hidden.detach().to("cpu", torch.float16).contiguous()
        self.hidden_dim = int(h_cpu.shape[-1])

        k = self.capture_topk
        step_ti = step_tl = None
        if k > 0 and step_logits is not None:
            v = int(step_logits.shape[-1])
            kk = min(k, v)
            vals, idx = torch.topk(step_logits.detach().float(), kk, dim=-1)
            step_ti = idx.to("cpu", torch.int32).contiguous()
            step_tl = vals.to("cpu", torch.float16).contiguous()
            if kk < k:
                pad_i = torch.zeros((a, k - kk), dtype=torch.int32)
                pad_l = torch.full((a, k - kk), -1e4, dtype=torch.float16)
                step_ti = torch.cat([step_ti, pad_i], dim=-1)
                step_tl = torch.cat([step_tl, pad_l], dim=-1)

        first_is_assistant = self.n_assistant > 0 or self.pending_topk is not None
        step_labels = [
            ids_list[0] if first_is_assistant else IGNORE_INDEX,
            *ids_list[1:],
        ]
        self.n_assistant += sum(1 for v in step_labels if v != IGNORE_INDEX)
        self.ids.extend(ids_list)
        self.labels.extend(step_labels)
        self.hiddens.append(h_cpu)

        if k > 0:
            ti_rows = torch.zeros((a, k), dtype=torch.int32)
            tl_rows = torch.zeros((a, k), dtype=torch.float16)
            if self.pending_topk is not None:
                ti_rows[0] = self.pending_topk[0]
                tl_rows[0] = self.pending_topk[1]
            if a > 1 and step_ti is not None:
                ti_rows[1:] = step_ti[:a - 1]
                tl_rows[1:] = step_tl[:a - 1]
            self.topk_ids.append(ti_rows)
            self.topk_lp.append(tl_rows)
            if step_ti is not None:
                self.pending_topk = (step_ti[a - 1].clone(), step_tl[a - 1].clone())
            else:
                self.pending_topk = (
                    torch.zeros((k,), dtype=torch.int32),
                    torch.zeros((k,), dtype=torch.float16),
                )
        else:
            # Mark that the next step's token 0 is a sampled assistant token.
            self.pending_topk = (torch.empty(0), torch.empty(0))

        # On EOS, append the final sampled token when the generator appended it
        # past step_ids[-1] (position T-1's hidden state is never read by
        # shifted CE or _forward_mtp, so a zero placeholder is exact).
        if final_token is not None:
            self.ids.append(int(final_token))
            self.labels.append(int(final_token))
            self.n_assistant += 1
            self.hiddens.append(torch.zeros((1, self.hidden_dim), dtype=torch.float16))
            if k > 0 and self.pending_topk is not None:
                self.topk_ids.append(self.pending_topk[0].unsqueeze(0))
                self.topk_lp.append(self.pending_topk[1].unsqueeze(0))
        self._trim()

    def finalize(self) -> Optional[dict]:
        if len(self.ids) < 2 or not self.hiddens:
            return None
        sup = sum(1 for v in self.labels[1:] if v != IGNORE_INDEX)
        if sup == 0:
            return None
        th = torch.cat(self.hiddens, dim=0)
        out = {
            "input_ids": self.ids,
            "labels": self.labels,
            "trunk_hidden": th,
        }
        if self.capture_topk > 0 and self.topk_ids:
            out["topk_ids"] = torch.cat(self.topk_ids, dim=0)
            out["topk_logprobs"] = torch.cat(self.topk_lp, dim=0)
        return out


class _GeneratorMTPObserver:
    """Attached to ``exllamav3.Generator.mtp_observer`` by
    :meth:`ContinualMTP.attach_generator`. Captures per-job prefill/decode
    trunk hidden states (and optional top-K logits) plus acceptance stats,
    feeding completed turns straight into :meth:`ContinualMTP.record_turn`."""

    def __init__(self, controller: "ContinualMTP"):
        self.controller = controller
        self._inflight: dict[int, _InFlightCapture] = {}

    def _get(self, job) -> _InFlightCapture:
        jid = id(job)
        cap = self._inflight.get(jid)
        if cap is None:
            cfg = self.controller.config
            cap = _InFlightCapture(cfg.max_window_tokens, cfg.capture_topk)
            self._inflight[jid] = cap
        return cap

    def on_prefill(self, job, prefill_ids: torch.Tensor, target_hidden: torch.Tensor) -> None:
        self._get(job).append_prefill(prefill_ids, target_hidden)

    def on_decode_step(
        self,
        job,
        step_ids: torch.Tensor,
        step_hidden: torch.Tensor,
        step_logits: Optional[torch.Tensor],
        final_token: Optional[int] = None,
    ) -> None:
        self._get(job).append_decode(step_ids, step_hidden, step_logits, final_token=final_token)

    def on_job_requeue(self, old_job, new_job) -> None:
        cap = self._inflight.pop(id(old_job), None)
        if cap is not None:
            self._inflight[id(new_job)] = cap

    def on_job_abort(self, job) -> None:
        self._inflight.pop(id(job), None)

    def on_job_complete(self, job) -> None:
        cap = self._inflight.pop(id(job), None)
        accepted = int(getattr(job, "accepted_draft_tokens", 0))
        rejected = int(getattr(job, "rejected_draft_tokens", 0))
        drafted = accepted + rejected
        if cap is None:
            if drafted > 0:
                self.controller.watchdog.record(accepted, drafted)
            return
        data = cap.finalize()
        if data is None or cap.n_assistant < self.controller.config.min_assistant_tokens:
            if drafted > 0:
                self.controller.watchdog.record(accepted, drafted)
            return
        self.controller.record_turn(
            data["input_ids"],
            data["labels"],
            trunk_hidden=data["trunk_hidden"],
            topk_ids=data.get("topk_ids"),
            topk_logprobs=data.get("topk_logprobs"),
            accepted=accepted if drafted > 0 else None,
            drafted=drafted if drafted > 0 else None,
        )


class ContinualMTP:
    """Drop-in continual MTP adaptation + periodic EXL3 baking controller.

    Wraps an MTP-enabled :class:`RealtimeQLoRA` so hosts (e.g. TabbyAPI) only
    need two integration points: :meth:`attach_generator` on startup and
    :meth:`step_idle` (or explicit :meth:`train_idle` / :meth:`bake`) when
    the GPU is idle. :meth:`record_turn` is also available for custom callers.
    """

    def __init__(
        self,
        rt,
        config: Optional[ContinualMTPConfig] = None,
    ):
        self.rt = rt
        self.config = config or ContinualMTPConfig()
        self.buffer = ContinualMTPBuffer(
            max_bytes=self.config.max_buffer_bytes,
            max_turns=self.config.max_buffer_turns,
            low_accept_weight=self.config.low_accept_weight,
            seed=self.config.seed,
        )
        self.watchdog = MTPAcceptanceWatchdog(
            window=self.config.watchdog_window,
            min_turns=self.config.watchdog_min_turns,
            max_drop=self.config.watchdog_max_drop,
        )
        self._observer = _GeneratorMTPObserver(self)
        self._attached_generators: list = []
        self._last_bake_step: int = int(getattr(rt, "step", 0))
        self._active_overlay: Optional[str] = None
        self._last_good_overlay: Optional[str] = None

    def attach_generator(self, generator, attach_rt: bool = True) -> None:
        """Attach directly to an ``exllamav3.Generator`` so completed MTP
        generations automatically feed this controller's host-RAM ring buffer
        (with exact cached ``trunk_hidden``, optional top-K logits, assistant
        masking, and draft acceptance stats) -- zero host-side plumbing.

        When ``attach_rt=True`` (default), also attaches ``generator`` to the
        underlying :class:`RealtimeQLoRA` if not already attached."""
        if attach_rt and hasattr(self.rt, "attach_generator"):
            gens = getattr(self.rt, "_generators", ())
            if generator not in gens:
                self.rt.attach_generator(generator)
        generator.mtp_observer = self._observer
        if generator not in self._attached_generators:
            self._attached_generators.append(generator)

    def detach_generator(self, generator) -> None:
        """Remove this controller's observer from ``generator``."""
        if getattr(generator, "mtp_observer", None) is self._observer:
            generator.mtp_observer = None
        if generator in self._attached_generators:
            self._attached_generators.remove(generator)

    def record_turn(
        self,
        input_ids: Optional[Sequence[int]] = None,
        labels: Optional[Sequence[int]] = None,
        *,
        messages: Optional[Sequence[dict]] = None,
        trunk_hidden: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        topk_logprobs: Optional[torch.Tensor] = None,
        accepted: Optional[int] = None,
        drafted: Optional[int] = None,
    ) -> dict:
        """Record one completed generation turn in host RAM (non-blocking).

        Pass either pre-tokenized ``(input_ids, labels)`` (recommended -- pairs
        with optional ``trunk_hidden`` and ``topk_ids``/``topk_logprobs``, and
        tail-crops 50k+ agentic sessions to ``config.max_window_tokens``) or
        ``messages`` (rendered through ``rt`` on ingest).
        """
        accept_rate = None
        if accepted is not None and drafted is not None and drafted > 0:
            accept_rate = self.watchdog.record(accepted, drafted)

        if input_ids is not None:
            if labels is None:
                labels = list(input_ids)
            ids, lbl, th, ti, tl = tail_window_crop(
                input_ids, labels, self.config.max_window_tokens,
                trunk_hidden=trunk_hidden,
                topk_ids=topk_ids,
                topk_logprobs=topk_logprobs,
            )
            sample: dict = {"input_ids": ids, "labels": lbl}
            if th is not None:
                sample["trunk_hidden"] = th
            if ti is not None:
                sample["topk_ids"] = ti
                sample["topk_logprobs"] = tl
            tokens = len(ids)
        elif messages is not None:
            sample = {"messages": list(messages), "last_turn_only": True}
            tokens = None
        else:
            raise ValueError("record_turn requires either input_ids or messages")

        turn_id = self.buffer.add(sample, accept_rate=accept_rate)
        return {
            "turn_id": turn_id,
            "tokens": tokens,
            "accept_rate": accept_rate,
            "buffered_turns": self.buffer.num_turns,
            "buffered_bytes": self.buffer.total_bytes,
            "should_rollback": self.watchdog.should_rollback(),
        }

    def train_idle(
        self,
        max_turns: Optional[int] = None,
        *,
        lr: Optional[float] = None,
        force: bool = False,
        lock_timeout: Optional[float] = None,
    ) -> Optional[dict]:
        """Run one idle training burst on a rejection-prioritized recent +
        replay batch from the host-RAM buffer. Returns ``None`` if fewer than
        ``min_new_turns_to_train`` new turns have arrived (unless ``force=True``)."""
        if not force and self.buffer.untrained_new < self.config.min_new_turns_to_train:
            return None
        n = max_turns if max_turns is not None else self.config.train_batch_turns
        batch = self.buffer.sample_batch(n, recent_fraction=self.config.recent_fraction)
        if not batch:
            return None
        return self.rt.ingest(batch, lr=lr, lock_timeout=lock_timeout)

    def bake(
        self,
        out_path: Optional[str] = None,
        *,
        bits: Optional[float] = None,
        codebook: Optional[str] = None,
        lock_timeout: Optional[float] = None,
        quantize_fn=None,
        reload_fn=None,
    ) -> dict:
        """Bake accumulated MTP LoRA deltas into EXL3 weights and arm the
        acceptance-rate watchdog."""
        prev = self._active_overlay
        rec = self.rt.bake_mtp(
            out_path=out_path,
            bits=bits if bits is not None else self.config.bake_bits,
            codebook=codebook if codebook is not None else self.config.bake_codebook,
            include_unadapted=self.config.bake_include_unadapted,
            save_master=self.config.bake_save_master,
            seed=self.config.seed + int(getattr(self.rt, "step", 0)),
            lock_timeout=lock_timeout,
            quantize_fn=quantize_fn,
            reload_fn=reload_fn,
        )
        self._last_good_overlay = prev
        self._active_overlay = rec.get("path")
        self._last_bake_step = int(getattr(self.rt, "step", 0))
        self.watchdog.on_bake(prev_overlay_path=prev)
        return rec

    def rollback(
        self,
        overlay_path: Optional[str] = None,
        *,
        lock_timeout: Optional[float] = None,
        quantize_fn=None,
        reload_fn=None,
    ) -> dict:
        """Roll back to ``overlay_path`` (default: the watchdog's last-good
        overlay, or ``"base"`` if none)."""
        target = overlay_path
        if target is None:
            wt = self.watchdog.rollback_target
            target = None if wt in (None, "base") else wt
        rec = self.rt.rollback_mtp(
            overlay_path=target,
            lock_timeout=lock_timeout,
            quantize_fn=quantize_fn,
            reload_fn=reload_fn,
        )
        self._active_overlay = target
        self._last_bake_step = int(getattr(self.rt, "step", 0))
        self.watchdog.on_rollback()
        return rec

    def step_idle(
        self,
        max_turns: Optional[int] = None,
        *,
        lr: Optional[float] = None,
        force_train: bool = False,
        force_bake: bool = False,
        out_path: Optional[str] = None,
        lock_timeout: Optional[float] = None,
        quantize_fn=None,
        reload_fn=None,
    ) -> dict:
        """Single drop-in idle hook:
        1. If the acceptance watchdog detected a regression, roll back automatically.
        2. Otherwise run an idle training burst (if enough new turns arrived).
        3. If ``bake_every_steps`` has elapsed (or ``force_bake``), bake into EXL3.
        """
        if self.config.auto_rollback and self.watchdog.should_rollback():
            rb = self.rollback(
                lock_timeout=lock_timeout,
                quantize_fn=quantize_fn,
                reload_fn=reload_fn,
            )
            return {"trained": None, "baked": None, "rolled_back": rb}

        train_stats = self.train_idle(
            max_turns=max_turns, lr=lr, force=force_train,
            lock_timeout=lock_timeout,
        )
        bake_rec = None
        steps_since = int(getattr(self.rt, "step", 0)) - self._last_bake_step
        should_bake = force_bake or (
            self.config.bake_every_steps > 0
            and steps_since >= self.config.bake_every_steps
            and train_stats is not None
            and train_stats.get("steps", 0) > 0
        )
        if should_bake:
            bake_rec = self.bake(
                out_path=out_path,
                lock_timeout=lock_timeout,
                quantize_fn=quantize_fn,
                reload_fn=reload_fn,
            )
        return {"trained": train_stats, "baked": bake_rec, "rolled_back": None}

    def stats(self) -> dict:
        return {
            "step": int(getattr(self.rt, "step", 0)),
            "steps_since_bake": int(getattr(self.rt, "step", 0)) - self._last_bake_step,
            "active_overlay": self._active_overlay,
            "buffered_turns": self.buffer.num_turns,
            "buffered_bytes": self.buffer.total_bytes,
            "untrained_new": self.buffer.untrained_new,
            "watchdog": self.watchdog.stats(),
        }
