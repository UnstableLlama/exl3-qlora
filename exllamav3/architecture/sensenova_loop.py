from __future__ import annotations
from typing_extensions import override
import json
import math
import os

from .qwen3_5 import Qwen3_5VLBaseConfig, Qwen3_5BaseModel
from .qwen3_5_mtp import Qwen3_5MTPModel
from .qwen3_vl import Qwen3VLVisionModel
from ..modules import TransformerBlock
from ..modules.hyperconnections import HyperConnection

# SenseNova Loop (e.g. SenseNova-Loop-9B). Reference: modeling_sensenova_loop.py.
#
# - Qwen3.5 dense hybrid backbone (3 GatedDeltaNet + 1 full Attention per 4 layers), plus optional
#   stock Qwen3.5 vision tower and MTP head
# - Layers [loop_start, loop_end) execute loop_passes times via config.layer_map, sharing physical
#   weights while keeping independent KV and GDN recurrent cache slots per visit
# - Optional mHC region [mhc_start, mhc_end) runs hc_mult parallel fp32 residual streams using
#   HyperConnection (log-space Sinkhorn, hc_eps=0, non-transposed mix @ x), expanding at mhc_start
#   and mean-collapsing at mhc_end - 1 on every pass


class SenseNovaLoopConfig(Qwen3_5VLBaseConfig):
    arch_string = "SenseNovaLoopForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        with open(os.path.join(directory, "config.json"), encoding = "utf8") as f:
            raw_cfg = json.load(f)
        has_vision = (
            isinstance(raw_cfg.get("vision_config"), dict)
            and os.path.isfile(os.path.join(directory, "preprocessor_config.json"))
        )

        super().__init__(
            directory,
            "text_config",
            SenseNovaLoopModel,
            Qwen3VLVisionModel if has_vision else None,
            Qwen3_5MTPModel,
            **kwargs,
        )

        # Loop execution plan
        loop = self.read_cfg(dict, "loop_settings", None)
        assert isinstance(loop, dict), "SenseNovaLoop: loop_settings is required"
        start = loop.get("start")
        end = loop.get("end")
        count = loop.get("eval_count")
        n = self.num_hidden_layers
        assert all(type(v) is int for v in (start, end, count)) and 0 <= start < end <= n and count >= 1, \
            f"SenseNovaLoop: invalid loop_settings interval or eval_count: {loop}"
        assert loop.get("counts") == [count], \
            f"SenseNovaLoop: only fixed-count loop checkpoints are supported, got counts={loop.get('counts')}"
        self.loop_start = start
        self.loop_end = end
        self.loop_passes = count

        # Optional mHC (manifold-constrained hyper-connections) region
        mhc = self.read_cfg(dict, "mhc", None)
        if mhc is not None:
            allowed = {"start", "end", "streams", "iterations", "fixed_identity", "pre_scale"}
            unknown = set(mhc) - allowed
            assert not unknown, f"SenseNovaLoop: unknown mhc fields {unknown}"
            mhc_start = mhc.get("start")
            mhc_end = mhc.get("end")
            streams = mhc.get("streams")
            iterations = mhc.get("iterations")
            fixed_identity = mhc.get("fixed_identity")
            pre_scale = mhc.get("pre_scale", 1.0)
            assert all(type(v) is int for v in (mhc_start, mhc_end, streams, iterations)), \
                f"SenseNovaLoop: invalid mhc integer fields: {mhc}"
            assert 0 <= mhc_start < mhc_end <= n and streams in (2, 4) and iterations >= 1, \
                f"SenseNovaLoop: invalid mhc range, streams or iterations: {mhc}"
            assert type(fixed_identity) is bool, "SenseNovaLoop: mhc.fixed_identity must be a bool"
            assert isinstance(pre_scale, (int, float)) and not isinstance(pre_scale, bool) \
                and math.isfinite(pre_scale) and pre_scale > 0, \
                f"SenseNovaLoop: invalid mhc.pre_scale: {pre_scale}"
            phases = ((0, start), (start, end), (end, n))
            assert any(lo <= mhc_start < mhc_end <= hi for lo, hi in phases), \
                "SenseNovaLoop: mhc region cannot cross a loop phase boundary"
            self.mhc_start = mhc_start
            self.mhc_end = mhc_end
            self.mhc_streams = streams
            self.mhc_iterations = iterations
            self.mhc_fixed_identity = fixed_identity
            self.mhc_pre_scale = float(pre_scale)
        else:
            self.mhc_start = 0
            self.mhc_end = 0
            self.mhc_streams = 1
            self.mhc_iterations = 0
            self.mhc_fixed_identity = False
            self.mhc_pre_scale = 1.0

    def loop_layer_map(self) -> list[int] | None:
        if self.loop_passes <= 1:
            return None
        loop = list(range(self.loop_start, self.loop_end))
        return list(range(self.loop_start)) + loop * self.loop_passes + list(range(self.loop_end, self.num_hidden_layers))


class SenseNovaLoopModel(Qwen3_5BaseModel):
    config_class = SenseNovaLoopConfig

    def __init__(
        self,
        config: SenseNovaLoopConfig,
        **kwargs,
    ):
        loop_map = config.loop_layer_map()
        assert not config.layer_map_str and config.layer_map in (None, loop_map), \
            "SenseNovaLoop: the layer map is fixed by the model's loop configuration"
        config.layer_map = loop_map

        super().__init__(
            config = config,
            key_prefix = "model.language_model",
            use_moe = False,
            **kwargs,
        )

        # Attach HyperConnection routers to layers inside the mHC region
        for idx in range(config.mhc_start, config.mhc_end):
            m_idx = self.first_block_idx + idx
            block = self.modules[m_idx]

            def make_hc(site_name: str) -> HyperConnection:
                return HyperConnection(
                    config = config,
                    key = f"model.language_model.layers.{idx}.{site_name}",
                    hc_mult = config.mhc_streams,
                    hidden_size = config.hidden_size,
                    sinkhorn_iters = config.mhc_iterations,
                    hc_eps = 0.0,
                    rms_norm_eps = 1e-6,
                    comb = not config.mhc_fixed_identity,
                    key_fn_suffix = ".weight",
                    key_base_suffix = ".bias",
                    key_scale_suffix = None,
                    transpose_comb = False,
                    pre_scale = config.mhc_pre_scale,
                )

            self.modules[m_idx] = TransformerBlock(
                config = config,
                key = block.key,
                layer_idx = block.layer_idx,
                attn_hc = make_hc("mhc_attn"),
                attn_norm = block.attn_norm,
                attn = block.attn,
                mlp_hc = make_hc("mhc_ffn"),
                mlp_norm = block.mlp_norm,
                mlp = block.mlp,
                hc_enter = (idx == config.mhc_start),
                hc_leave = (idx == config.mhc_end - 1),
            )

    @override
    def conversion_schedule(self):
        # Looped layers quantize on their last pass against Hessians accumulated across every pass
        c = self.config
        if c.loop_layer_map() is None:
            return super().conversion_schedule()
        first = self.first_block_idx
        loop = range(first + c.loop_start, first + c.loop_end)
        steps = [(i, 0, "full") for i in range(loop.start)]
        for p in range(c.loop_passes):
            steps += [(i, p, "full" if p == c.loop_passes - 1 else "capture") for i in loop]
        steps += [(i, 0, "full") for i in range(loop.stop, len(self.modules))]
        return steps
