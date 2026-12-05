# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8A16 on XPU: int8 weights (compressed-tensors pack-quantized, uint8b128)
with BF16/FP16 activations, for dense linears and routed experts.

Dense linears take `TritonW4A16LinearKernel` with 8-bit weights (the oneDNN
kernels ahead of it take int4 only); routed experts take the Triton WNA16
experts (the XPU grouped GEMM takes int4 only). Both kernels keep the weights
int8 in memory and dequantise them in registers.

Selection and layout tests run anywhere, on a mocked XPU platform. The numeric
tests launch the Triton kernels: on CPU under `TRITON_INTERPRET=1` (FP16/FP32;
the interpreter has no BF16 matmul), on an XPU card natively with BF16 too.
"""

import os

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from compressed_tensors.quantization import QuantizationArgs
from torch import nn

# Imported up front, on the real platform: the oracle imports it lazily, and
# under a mocked XPU its import chain would load the XPU kernels package.
import vllm.model_executor.layers.quantization.online.requantization  # noqa: F401
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.kernels.linear import choose_mp_linear_kernel
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
    TritonW4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.xpu import (
    XPUwNa16LinearKernel,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.oracle import int_wna16
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt4Static,
    kInt8Static,
)
from vllm.platforms import PlatformEnum, current_platform
from vllm.scalar_type import scalar_types

ON_XPU = current_platform.is_xpu()
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
needs_kernel_run = pytest.mark.skipif(
    not (ON_XPU or INTERPRET),
    reason="launches a Triton kernel: needs an XPU or TRITON_INTERPRET=1",
)
DEVICE = "xpu" if ON_XPU else "cpu"
# The Triton interpreter computes in numpy, which has no bfloat16.
DTYPES = [torch.float16, torch.bfloat16] if ON_XPU else [torch.float16]


@pytest.fixture(autouse=True)
def _no_tp(monkeypatch):
    """Parameters read the TP rank at construction; run as a single rank."""
    from vllm.model_executor import parameter

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)


def _mock_platform(monkeypatch, kind: str) -> None:
    """Make `current_platform` answer as XPU or CUDA. A no-op on a real XPU
    asked for XPU."""
    if kind == "xpu" and ON_XPU:
        return
    enum = {"xpu": PlatformEnum.XPU, "cuda": PlatformEnum.CUDA}[kind]
    monkeypatch.setattr(current_platform, "_enum", enum)
    answers = {
        "is_xpu": kind == "xpu",
        "is_cuda": kind == "cuda",
        "is_cuda_alike": kind == "cuda",
        "is_rocm": False,
        "is_cpu": False,
    }
    for name, value in answers.items():
        monkeypatch.setattr(current_platform, name, lambda v=value: v)
    capability = None if kind == "xpu" else (9, 0)

    def get_device_capability(*args, **kwargs):
        if capability is None:
            return None
        from vllm.platforms.interface import DeviceCapability

        return DeviceCapability(*capability)

    monkeypatch.setattr(
        current_platform, "get_device_capability", get_device_capability
    )
    monkeypatch.setattr(
        current_platform, "has_device_capability", lambda *a, **k: kind == "cuda"
    )


def _mp_config(weight_type, group_size, k=2048, n=1024):
    return MPLinearLayerConfig(
        full_weight_shape=(k, n),
        partition_weight_shape=(k, n),
        weight_type=weight_type,
        act_type=torch.bfloat16,
        group_size=group_size,
        zero_points=False,
    )


def _quant_int8(w: torch.Tensor, group_size: int):
    """Symmetric RTN int8, per output channel (group_size -1) or per group:
    `[N, K]` int8 values and `[N, K // group]` scales, as llm-compressor
    writes them."""
    n, k = w.shape
    g = k if group_size == -1 else group_size
    wg = w.float().view(n, k // g, g)
    s = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(wg / s), -128, 127).to(torch.int8).view(n, k)
    return q, s.squeeze(2)


def _dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    g = k // s.shape[1]
    return (q.float().view(n, s.shape[1], g) * s.float().unsqueeze(2)).view(n, k)


# ---------------------------------------------------------------- dense


@pytest.mark.parametrize("group_size", [-1, 128])
def test_dense_w8a16_selects_triton_on_xpu(monkeypatch, group_size):
    _mock_platform(monkeypatch, "xpu")
    kernel = choose_mp_linear_kernel(_mp_config(scalar_types.uint8b128, group_size))
    assert kernel is TritonW4A16LinearKernel


@pytest.mark.parametrize("group_size", [-1, 128])
def test_dense_int4_stays_on_onednn_on_xpu(monkeypatch, group_size):
    _mock_platform(monkeypatch, "xpu")
    config = _mp_config(scalar_types.uint4b8, group_size)
    assert choose_mp_linear_kernel(config) is XPUwNa16LinearKernel
    ok, reason = TritonW4A16LinearKernel.can_implement(config)
    assert not ok and "uint8b128" in reason


def test_dense_int8_triton_unchanged_on_cuda(monkeypatch):
    """CUDA keeps Marlin/Machete for 8-bit; the Triton kernel still refuses."""
    _mock_platform(monkeypatch, "cuda")
    ok, reason = TritonW4A16LinearKernel.can_implement(
        _mp_config(scalar_types.uint8b128, -1)
    )
    assert not ok and "8-bit" in reason


@pytest.mark.parametrize("group_size", [-1, 128])
def test_dense_w8a16_weight_shapes(monkeypatch, group_size):
    """The scheme allocates exactly the checkpoint tensors llm-compressor writes
    for an int8 pack-quantized linear: `weight_packed` [N, K/4] int32 and
    `weight_scale` [N, K/group] (or [N, 1] per channel)."""
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsWNA16,
    )

    _mock_platform(monkeypatch, "xpu")
    n, k = 512, 1024
    q, s = _quant_int8(torch.randn(n, k), group_size)
    scheme = CompressedTensorsWNA16(
        strategy="channel" if group_size == -1 else "group",
        num_bits=8,
        group_size=None if group_size == -1 else group_size,
    )
    layer = nn.Module()
    scheme.create_weights(
        layer,
        output_size=n,
        input_size=k,
        output_partition_sizes=[n],
        input_size_per_partition=k,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *a, **kw: None,
    )
    assert isinstance(scheme.kernel, TritonW4A16LinearKernel)
    assert layer.weight_packed.dtype == torch.int32
    assert layer.weight_packed.shape == pack_to_int32(q, 8).shape == (n, k // 4)
    assert layer.weight_scale.shape == s.shape


@needs_kernel_run
@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("dtype", DTYPES)
def test_dense_w8a16_matches_reference(monkeypatch, group_size, dtype):
    """Checkpoint tensors -> scheme -> kernel layout -> GEMM, against the
    dequantised weight in FP32."""
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsWNA16,
    )

    _mock_platform(monkeypatch, "xpu")
    torch.manual_seed(0)
    m, n, k = 5, 256, 512
    q, s = _quant_int8(torch.randn(n, k), group_size)
    scheme = CompressedTensorsWNA16(
        strategy="channel" if group_size == -1 else "group",
        num_bits=8,
        group_size=None if group_size == -1 else group_size,
    )
    layer = nn.Module()
    scheme.create_weights(
        layer,
        output_size=n,
        input_size=k,
        output_partition_sizes=[n],
        input_size_per_partition=k,
        params_dtype=dtype,
        weight_loader=lambda *a, **kw: None,
    )
    layer.weight_packed.data.copy_(pack_to_int32(q, 8))
    layer.weight_scale.data.copy_(s.to(dtype))
    layer.to(DEVICE)
    scheme.process_weights_after_loading(layer)
    x = torch.randn(m, k, dtype=dtype, device=DEVICE)
    out = scheme.apply_weights(layer, x, None)
    ref = x.float() @ _dequant(q, s.to(dtype)).to(DEVICE).t()
    assert out.shape == (m, n) and out.dtype == dtype
    torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=2e-2)


# ---------------------------------------------------------------- experts


def test_xpu_priority_has_triton_after_xpu(monkeypatch):
    _mock_platform(monkeypatch, "xpu")
    assert int_wna16._get_priority_backends() == [
        WNA16MoEBackend.XPU,
        WNA16MoEBackend.TRITON,
    ]


def test_xpu_triton_experts_take_8bit_only(monkeypatch):
    _mock_platform(monkeypatch, "xpu")
    reason = int_wna16._weight_key_incompatibility_reason
    assert reason(WNA16MoEBackend.TRITON, kInt8Static) is None
    assert reason(WNA16MoEBackend.TRITON, kInt4Static) is not None
    assert reason(WNA16MoEBackend.XPU, kInt4Static) is None
    _mock_platform(monkeypatch, "cuda")
    assert reason(WNA16MoEBackend.TRITON, kInt4Static) is None


def _w8a16_args(group_size: int) -> QuantizationArgs:
    return QuantizationArgs(
        num_bits=8,
        type="int",
        symmetric=True,
        strategy="channel" if group_size == -1 else "group",
        group_size=None if group_size == -1 else group_size,
    )


@pytest.mark.parametrize("group_size", [-1, 128])
def test_xpu_w8a16_experts_select_triton(monkeypatch, group_size):
    _mock_platform(monkeypatch, "xpu")
    config = make_dummy_moe_config(
        num_experts=8, experts_per_token=2, hidden_dim=2048, intermediate_size=512
    )
    backend, experts_cls = int_wna16.select_wna16_moe_backend(
        config, kInt8Static, _w8a16_args(group_size), False, False
    )
    assert backend == WNA16MoEBackend.TRITON
    assert experts_cls is TritonWNA16Experts


@pytest.mark.parametrize("group_size", [-1, 128])
def test_ct_w8a16_moe_method_shapes(monkeypatch, group_size):
    """qwen4_moe expert shapes (hidden 2048, moe_intermediate 512) under the
    compressed-tensors WNA16 MoE method: per-channel is accepted on the Triton
    experts, and the buffers match the per-expert checkpoint tensors."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
        CompressedTensorsWNA16MoEMethod,
    )

    _mock_platform(monkeypatch, "xpu")
    e, h, i = 4, 2048, 512
    moe = make_dummy_moe_config(
        num_experts=e, experts_per_token=2, hidden_dim=h, intermediate_size=i
    )
    method = CompressedTensorsWNA16MoEMethod(_w8a16_args(group_size), None, moe)
    assert method.wna16_backend == WNA16MoEBackend.TRITON
    layer = nn.Module()
    method.create_weights(layer, e, h, i, torch.bfloat16)
    groups13 = 1 if group_size == -1 else h // group_size
    groups2 = 1 if group_size == -1 else i // group_size
    # Per expert the checkpoint holds gate/up [I, H/4] and down [H, I/4].
    gate_q, gate_s = _quant_int8(torch.randn(i, h), group_size)
    down_q, down_s = _quant_int8(torch.randn(h, i), group_size)
    assert pack_to_int32(gate_q, 8).shape == (i, h // 4)
    assert pack_to_int32(down_q, 8).shape == (h, i // 4)
    assert layer.w13_weight_packed.shape == (e, 2 * i, h // 4)
    assert layer.w2_weight_packed.shape == (e, h, i // 4)
    assert layer.w13_weight_scale.shape == (e, 2 * i, groups13)
    assert layer.w2_weight_scale.shape == (e, h, groups2)
    assert gate_s.shape == (i, groups13) and down_s.shape == (h, groups2)
    qc = method.get_fused_moe_quant_config(layer)
    assert qc.use_int8_w8a16
    assert qc.block_shape == [0, group_size]


def _align(topk_ids: torch.Tensor, num_experts: int, block_m: int):
    """Reference moe_align_block_size: token slots grouped by expert, each
    expert padded to a multiple of block_m with the invalid index."""
    flat = topk_ids.flatten().cpu()
    pad = flat.numel()
    ids: list[int] = []
    eids: list[int] = []
    for e in range(num_experts):
        idx = (flat == e).nonzero().flatten().tolist()
        if not idx:
            continue
        n = -(-len(idx) // block_m) * block_m
        ids += idx + [pad] * (n - len(idx))
        eids += [e] * (n // block_m)
    return (
        torch.tensor(ids, dtype=torch.int32, device=DEVICE),
        torch.tensor(eids, dtype=torch.int32, device=DEVICE),
        torch.tensor([len(ids)], dtype=torch.int32, device=DEVICE),
    )


@needs_kernel_run
@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("dtype", DTYPES)
def test_w8a16_experts_gemm_matches_reference(monkeypatch, group_size, dtype):
    """Checkpoint layout -> TRITON conversion -> the gptq/awq fused-MoE kernel
    with int8 weights, against the dequantised experts in FP32. Per-channel
    scales (group -1) span each GEMM's own K."""
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        invoke_fused_moe_wna16_triton_kernel,
    )
    from vllm.triton_utils import tl

    torch.manual_seed(0)
    t, e, top_k, k, n = 7, 4, 2, 256, 96
    qs, ss = zip(*(_quant_int8(torch.randn(n, k), group_size) for _ in range(e)))
    w = torch.stack([pack_to_int32(q, 8) for q in qs])  # [E, N, K/4] CT layout
    scales = torch.stack(ss).to(dtype)  # [E, N, groups]
    b, _, b_scale, _, zp, _, _, _ = int_wna16.convert_to_wna16_moe_kernel_format(
        WNA16MoEBackend.TRITON,
        nn.Module(),
        _w8a16_args(group_size),
        w,
        w,
        scales,
        scales,
    )
    assert b.dtype == torch.uint8 and b.shape == (e, n, k) and zp is None
    x = torch.randn(t, k, dtype=dtype)
    topk_ids = torch.stack([torch.randperm(e)[:top_k] for _ in range(t)]).int()
    config = {"BLOCK_SIZE_M": 16, "GROUP_SIZE_M": 1, "SPLIT_K": 1}
    sorted_ids, expert_ids, num_post_padded = _align(topk_ids, e, 16)
    out = torch.zeros(t, top_k, n, dtype=dtype, device=DEVICE)
    compute = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}[dtype]
    invoke_fused_moe_wna16_triton_kernel(
        x.to(DEVICE),
        b.to(DEVICE),
        out,
        b_scale.to(DEVICE),
        None,
        None,
        sorted_ids,
        expert_ids,
        num_post_padded,
        False,
        top_k,
        config,
        compute_type=compute,
        use_int8_w8a16=True,
        use_int4_w4a16=False,
        block_shape=[0, group_size],
    )
    ref = torch.empty(t, top_k, n)
    for ti in range(t):
        for j in range(top_k):
            ex = int(topk_ids[ti, j])
            ref[ti, j] = x[ti].float() @ _dequant(qs[ex], scales[ex]).t()
    torch.testing.assert_close(out.float().cpu(), ref, atol=5e-2, rtol=2e-2)
