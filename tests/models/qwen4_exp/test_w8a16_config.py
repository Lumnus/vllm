# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The compressed-tensors W8A16 edition config for qwen4_moe, parsed on the
model's vLLM module names: which modules take int8 weight-only (W8A16) and
which stay BF16. No weights, no device: the config, the model's packed-module
mapping and its HF -> vLLM name mapper only.

The config is the one the W8A16 edition carries: int8 symmetric per output
channel, pack-quantized (4 values per int32), BF16 activations, on the routed
experts, attention q/k/v/o, GDN qkv/z/out and the shared expert. Router, shared
gate, GDN a/b, QSA indexer, hyper-connections, PLE, MTP, lm_head, embeddings
and vision stay BF16.
"""

import copy

import pytest

from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsWNA16,
)
from vllm.model_executor.layers.quantization.utils.checkpoint_int8 import (
    checkpoint_int8_quant_config,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_next import _router_gate_quant_config
from vllm.model_executor.models.utils import WeightsMapper

LM_RE = r"^(?!(.*\.)?mtp\.)(.*\.)?"
EXPERTS = rf"re:{LM_RE}layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
ATTN = rf"re:{LM_RE}layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|qkv_proj)$"
GDN = (
    rf"re:{LM_RE}layers\.\d+\.linear_attn\."
    r"(in_proj_qkv|in_proj_z|in_proj_qkvz|out_proj)$"
)
SHARED = (
    rf"re:{LM_RE}layers\.\d+\.mlp\.shared_expert\."
    r"(gate_proj|up_proj|down_proj|gate_up_proj)$"
)
W8A16_WEIGHTS = {
    "num_bits": 8,
    "type": "int",
    "symmetric": True,
    "strategy": "channel",
    "group_size": None,
    "block_structure": None,
    "dynamic": False,
    "actorder": None,
    "observer": "minmax",
    "observer_kwargs": {},
}
# The edition's quantization_config (config.json), field for field.
W8A16_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "quantization_status": "compressed",
    "kv_cache_scheme": None,
    "global_compression_ratio": None,
    "sparsity_config": {},
    "config_groups": {
        "group_0": {
            "format": "pack-quantized",
            "weights": W8A16_WEIGHTS,
            "input_activations": None,
            "output_activations": None,
            "targets": [EXPERTS, ATTN, GDN, SHARED],
        }
    },
    "ignore": [
        r"re:.*\.mlp\.gate$",
        r"re:.*\.mlp\.shared_expert_gate$",
        r"re:.*\.linear_attn\.(in_proj_a|in_proj_b|in_proj_ba)$",
        r"re:.*\.self_attn\.indexer\..*",
        r"re:.*_hyper_connection\..*",
        r"re:.*hyper_connection_mixer\..*",
        r"re:.*\.ple\..*",
        r"re:^(.*\.)?mtp\..*",
        r"re:^(.*\.)?lm_head$",
        r"re:.*embed_tokens$",
        r"re:^(.*\.)?visual\..*",
    ],
}

# qwen4_moe's packed-module mapping and HF -> vLLM mapper, as the XPU model
# class carries them (vllm/models/qwen4_exp/xpu/model.py packed_modules_mapping,
# qwen3_vl.py hf_to_vllm_mapper). Copied: the XPU model module imports
# torchvision through qwen3_vl, which a CPU test venv may not have.
PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "qkv": ["qkv"],
    "kv_proj": ["key_proj", "value_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
    "input_mix_weight_down_block_inject": [
        "input_mix_weight_down",
        "block_inject_weight",
    ],
}
MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "model.visual.": "visual.",
        "lm_head.": "language_model.lm_head.",
        "model.language_model.": "language_model.model.",
    }
)
LM = "language_model.model"

INT8 = [
    (f"{LM}.layers.3.self_attn.qkv_proj", QKVParallelLinear),
    (f"{LM}.layers.3.self_attn.o_proj", RowParallelLinear),
    (f"{LM}.layers.0.linear_attn.in_proj_qkvz", MergedColumnParallelLinear),
    (f"{LM}.layers.0.linear_attn.out_proj", RowParallelLinear),
    (f"{LM}.layers.0.mlp.shared_expert.gate_up_proj", MergedColumnParallelLinear),
    (f"{LM}.layers.0.mlp.shared_expert.down_proj", RowParallelLinear),
]
BF16 = [
    (f"{LM}.layers.0.linear_attn.in_proj_ba", MergedColumnParallelLinear),
    (f"{LM}.layers.3.self_attn.indexer.index_qk_proj", ReplicatedLinear),
    (
        f"{LM}.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject",
        MergedColumnParallelLinear,
    ),
    (f"{LM}.layers.0.mlp_hyper_connection.input_mix_weight_up", ReplicatedLinear),
    (f"{LM}.hyper_connection_mixer.input_mix_weight_down", ReplicatedLinear),
    ("language_model.lm_head", ParallelLMHead),
    ("visual.blocks.0.attn.qkv", QKVParallelLinear),
    ("mtp.layers.0.self_attn.qkv_proj", QKVParallelLinear),
    ("mtp.fc_hidden", ReplicatedLinear),
]


def _probe(cls):
    return cls.__new__(cls)


@pytest.fixture
def config() -> CompressedTensorsConfig:
    cfg = CompressedTensorsConfig.from_config(copy.deepcopy(W8A16_CONFIG))
    cfg.packed_modules_mapping = dict(PACKED)
    cfg.apply_vllm_mapper(MAPPER)
    return cfg


@pytest.mark.parametrize("name,cls", INT8, ids=[n for n, _ in INT8])
def test_w8a16_dense_modules(config, name, cls):
    scheme = config.get_scheme(_probe(cls), name)
    assert isinstance(scheme, CompressedTensorsWNA16)
    assert scheme.num_bits == 8 and scheme.strategy == "channel"
    assert scheme.group_size == -1 and scheme.symmetric


@pytest.mark.parametrize("name,cls", BF16, ids=[n for n, _ in BF16])
def test_bf16_modules(config, name, cls):
    assert not config.get_scheme_dict(_probe(cls), name)


@pytest.mark.parametrize("prefix", [f"{LM}.layers.0.mlp.experts"])
def test_w8a16_routed_experts(config, prefix):
    config._add_fused_moe_to_target_scheme_map()
    layer = _probe(RoutedExperts)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        sd = config.get_scheme_dict(layer, f"{prefix}.0.{proj}")
        w = sd["weights"]
        assert sd["input_activations"] is None
        assert (w.num_bits, w.strategy, w.symmetric) == (8, "channel", True)
        assert sd["format"] == "pack-quantized"
    assert not config.get_scheme_dict(layer, "mtp.layers.0.mlp.experts.0.gate_proj")


@pytest.mark.parametrize(
    "prefix,part",
    [
        (f"{LM}.layers.1.ple.kv_proj", "ple_kv"),
        (f"{LM}.layers.0.mlp.shared_expert_gate", "shared_gate"),
    ],
)
def test_checkpoint_int8_layers_stay_bf16(config, prefix, part):
    """These layers accept only INT8 W8A8 from a checkpoint and raise on an
    INT8 weight-only entry; the edition keeps them BF16, so no raise."""
    assert checkpoint_int8_quant_config(config, prefix, part) is None


def test_router_stays_bf16(config):
    assert _router_gate_quant_config(config, f"{LM}.layers.0.mlp.gate") is None
