"""
SenseNova Loop config validation, loop_layer_map, optional vision wiring, and conversion_schedule.
Synthetic config.json files only (no weights, no GPU).
"""

import copy
import json

import pytest

from exllamav3 import Config, Model
from exllamav3.architecture.qwen3_vl import Qwen3VLVisionModel

pytestmark = pytest.mark.nogpu

SENSENOVA_LOOP_CFG = {
    "architectures": ["SenseNovaLoopForConditionalGeneration"],
    "model_type": "sensenova_loop",
    "tie_word_embeddings": False,
    "image_token_id": 1002,
    "vision_start_token_id": 1000,
    "vision_end_token_id": 1001,
    "loop_settings": {
        "start": 1,
        "end": 5,
        "eval_count": 2,
        "counts": [2],
    },
    "mhc": {
        "start": 1,
        "end": 5,
        "streams": 2,
        "iterations": 20,
        "fixed_identity": False,
        "pre_scale": 1.0,
    },
    "text_config": {
        "full_attention_interval": 2,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 256,
        "intermediate_size": 512,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 32,
        "max_position_embeddings": 65536,
        "num_attention_heads": 4,
        "num_hidden_layers": 6,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 1024,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    },
    "vision_config": {
        "deepstack_visual_indexes": [],
        "model_type": "qwen3_5",
        "depth": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 128,
        "in_channels": 3,
        "intermediate_size": 256,
        "num_heads": 2,
        "num_position_embeddings": 2304,
        "out_hidden_size": 256,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
}

PREPROCESSOR_CFG = {
    "size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessor",
}


def _load(tmp_path, edit = None, with_preprocessor = True):
    cfg = copy.deepcopy(SENSENOVA_LOOP_CFG)
    if edit is not None:
        edit(cfg)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    if with_preprocessor and "vision_config" in cfg:
        (tmp_path / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR_CFG))
    return Config.from_directory(str(tmp_path))


def test_config_and_model_wiring(tmp_path):
    cfg = _load(tmp_path)
    assert cfg.loop_start == 1
    assert cfg.loop_end == 5
    assert cfg.loop_passes == 2
    assert cfg.loop_layer_map() == [0, 1, 2, 3, 4, 1, 2, 3, 4, 5]
    assert cfg.mhc_start == 1
    assert cfg.mhc_end == 5
    assert cfg.mhc_streams == 2
    assert cfg.mhc_iterations == 20
    assert cfg.mhc_fixed_identity is False
    assert cfg.mhc_pre_scale == 1.0
    assert cfg.model_classes.get("vision") is Qwen3VLVisionModel

    model = Model.from_config(cfg)
    assert cfg.layer_map == [0, 1, 2, 3, 4, 1, 2, 3, 4, 5]

    first = model.first_block_idx
    for idx in range(cfg.num_hidden_layers):
        block = model.modules[first + idx]
        in_mhc = cfg.mhc_start <= idx < cfg.mhc_end
        assert (block.attn_hc is not None) == in_mhc
        assert (block.mlp_hc is not None) == in_mhc
        assert block.hc_enter == (idx == cfg.mhc_start)
        assert block.hc_leave == (idx == cfg.mhc_end - 1)
        if in_mhc:
            assert block.attn_hc.hc_mult == 2
            assert block.attn_hc.hc_eps == 0.0
            assert block.attn_hc.transpose_comb is False
            assert block.attn_hc.key_fn_suffix == ".weight"
            assert block.attn_hc.key_base_suffix == ".bias"
            assert block.attn_hc.key_scale_suffix is None


def test_conversion_schedule(tmp_path):
    cfg = _load(tmp_path)
    model = Model.from_config(cfg)
    first = model.first_block_idx
    steps = model.conversion_schedule()

    expected = (
        [(i, 0, "full") for i in range(first + 1)]
        + [(first + l, 0, "capture") for l in range(1, 5)]
        + [(first + l, 1, "full") for l in range(1, 5)]
        + [(i, 0, "full") for i in range(first + 5, len(model.modules))]
    )
    assert steps == expected


def test_optional_vision_and_mhc(tmp_path):
    # Text-only (no vision_config) and no mhc
    def edit(cfg):
        cfg.pop("vision_config")
        cfg.pop("mhc")
        cfg["loop_settings"]["eval_count"] = 1
        cfg["loop_settings"]["counts"] = [1]

    cfg = _load(tmp_path, edit = edit, with_preprocessor = False)
    assert cfg.model_classes.get("vision") is None
    assert cfg.loop_layer_map() is None
    assert cfg.mhc_start == 0 and cfg.mhc_end == 0 and cfg.mhc_streams == 1
    model = Model.from_config(cfg)
    assert cfg.layer_map is None
    for idx in range(cfg.num_hidden_layers):
        block = model.modules[model.first_block_idx + idx]
        assert block.attn_hc is None and not block.hc_enter and not block.hc_leave


@pytest.mark.parametrize("mutator", [
    # counts != [eval_count]
    lambda c: c["loop_settings"].update(counts = [1, 2]),
    # mhc crosses loop_start boundary
    lambda c: c["mhc"].update(start = 0, end = 3),
    # mhc crosses loop_end boundary
    lambda c: c["mhc"].update(start = 3, end = 6),
    # unsupported stream count
    lambda c: c["mhc"].update(streams = 3),
    # unknown mhc field
    lambda c: c["mhc"].update(extra_flag = True),
    # invalid pre_scale
    lambda c: c["mhc"].update(pre_scale = 0.0),
])
def test_invalid_configs_rejected(tmp_path, mutator):
    with pytest.raises(AssertionError):
        _load(tmp_path, edit = mutator)
