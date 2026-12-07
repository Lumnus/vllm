# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_XPU_QWEN4_COMPILE over the INT8 W8A8 paths, on CPU.

Real ``Qwen4ExpDecoderLayer`` modules, built from the Qwen4-35B-A3B config with
the W4A8 RTN checkpoint's quantization config: compressed-tensors W8A8 INT8
(channel weights, dynamic per-token activations) on the HC up and down, the
shared expert and its gate, the GDN and attention projections and the PLE
key/value projection, on the XPU INT8 linear kernel; the routed experts are
W4A16-format int4 g128 behind the opaque MoE op. The served levers are on
(``VLLM_XPU_HC_UP_FUSED=3``, ``VLLM_XPU_HC_DOWN_FOLD=1`` and the MoE entry
switches), so the HC runs its folded INT8 ops.

What stands in for the XPU host:
1. the vllm-xpu-kernels ops these paths reach (``int8_gemm_w8a8``,
   ``int8_dense_w8a8_fused_gemm``, ``int8_dense_w8a8_gemm``, the per-token
   quant, the GDN core), as CPU functions with fakes;
2. a two-module stub of the vllm_xpu_kernels Python package, so
   ``vllm._xpu_ops`` imports;
3. the routed experts' kernel (inside the opaque MoE op; the runner's Python
   around the op is the real one);
4. the engine's per-platform choices a CPU build does not make: the GDN
   ``forward_xpu`` with the SYCL core, the QSA owner's opaque op, the MoE op
   entry, and the shared expert folded into the routed gather or not.

One GDN layer carrying PLE and one QSA layer are traced as the profile run does
(forward context without metadata, only the token dimension dynamic,
``fullgraph=True``). Each must give one graph with no break and no guard that
compares the token count with a constant (a Python branch on the row count,
which vLLM's guard-free graphs would freeze). The card boot of 0fea93cd11
failed here (the HC down projection's one-time log line); the build runs in a
subprocess, since it imports the XPU ops module under a patched platform."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")

LEVERS = {
    "VLLM_XPU_QWEN4_COMPILE": "1",
    "VLLM_XPU_HC_UP_FUSED": "3",
    "VLLM_XPU_HC_DOWN_FOLD": "1",
    "VLLM_XPU_MOE_ENTRY_QUANT": "1",
    "VLLM_XPU_W4A8_FUSED_MOE": "1",
    "VLLM_XPU_MOE_SHARED_IN_GATHER": "1",
    "VLLM_XPU_ATTN_META_ONCE": "1",
    "VLLM_XPU_MOE_TOPK_ROUTE": "1",
    "VLLM_XPU_MOE_ROUTE_FUSED": "1",
}

_DENSE = "re:^(?!(.*\\.)?mtp\\.)(.*\\.)?"
# The quantization_config of the W4A8 RTN edition (provenance dropped).
RTN_QUANT = {
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "quantization_status": "compressed",
    "kv_cache_scheme": None,
    "config_groups": {
        "group_0": {
            "targets": [
                _DENSE + "layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|o_proj"
                "|qkv_proj)$",
                _DENSE + "layers\\.\\d+\\.linear_attn\\.(in_proj_qkv|in_proj_z"
                "|in_proj_qkvz|out_proj)$",
                _DENSE + "layers\\.\\d+\\.mlp\\.shared_expert\\.(gate_proj|up_proj"
                "|down_proj|gate_up_proj)$",
                _DENSE + "layers\\.\\d+\\.(attn|mlp)_hyper_connection\\."
                "(input_mix_weight_down|block_inject_weight"
                "|input_mix_weight_down_block_inject)$",
                _DENSE + "layers\\.\\d+\\.(attn|mlp)_hyper_connection\\."
                "input_mix_weight_up$",
                _DENSE + "layers\\.\\d+\\.mlp\\.shared_expert_gate$",
                _DENSE + "layers\\.\\d+\\.ple\\.(key_proj|value_proj|kv_proj)$",
                "re:^(.*\\.)?lm_head$",
                _DENSE + "hyper_connection_mixer\\.input_mix_weight_up$",
                _DENSE + "hyper_connection_mixer\\.input_mix_weight_down$",
            ],
            "weights": {
                "num_bits": 8,
                "type": "int",
                "symmetric": True,
                "group_size": None,
                "strategy": "channel",
                "dynamic": False,
                "observer": "minmax",
            },
            "input_activations": {
                "num_bits": 8,
                "type": "int",
                "symmetric": True,
                "group_size": None,
                "strategy": "token",
                "dynamic": True,
                "observer": None,
            },
            "output_activations": None,
            "format": "int-quantized",
        },
        "group_1": {
            "targets": [
                _DENSE + "layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj"
                "|down_proj)$"
            ],
            "weights": {
                "num_bits": 4,
                "type": "int",
                "symmetric": True,
                "group_size": 128,
                "strategy": "group",
                "dynamic": False,
                "observer": "minmax",
            },
            "input_activations": None,
            "output_activations": None,
            "format": "pack-quantized",
        },
    },
    "ignore": [
        _DENSE + "layers\\.\\d+\\.mlp\\.gate$",
        _DENSE + "layers\\.\\d+\\.linear_attn\\.(in_proj_a|in_proj_b|in_proj_ba)$",
        _DENSE + "layers\\.\\d+\\.self_attn\\.indexer\\.index_qk_proj$",
        "re:^(.*\\.)?embed_tokens$",
        "re:^(.*\\.)?visual\\..*",
        "re:^(.*\\.)?mtp\\..*",
    ],
}

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4-35b-a3b" / "config.json"
_CONTEXTS: list = []


def _model_dir(root: Path) -> Path:
    import json

    cfg = json.loads(FIXTURE.read_text())
    cfg["quantization_config"] = RTN_QUANT
    text = cfg["text_config"]
    # Layers 0-2 GDN (PLE on layer 1), layer 3 QSA; fewer routed experts.
    text["num_hidden_layers"] = 4
    text["layer_types"] = text["layer_types"][:4]
    text["num_experts"] = 16
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg))
    return model


def _stub_xpu_kernels(root: Path) -> Path:
    pkg = root / "stubs" / "vllm_xpu_kernels"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('"""CPU test stub."""\n')
    for name, fn in (
        ("flash_attn_interface", "flash_attn_varlen_func"),
        ("rotary", "apply_rotary_emb"),
    ):
        (pkg / f"{name}.py").write_text(
            f"def {fn}(*args, **kwargs):\n    raise NotImplementedError\n"
        )
    return pkg.parent


def _register_kernel_standins(libs: list) -> None:
    import torch

    def q_rows(x):
        xf = x.float()
        s = (xf.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-10)
        return torch.round(xf / s).clamp(-128, 127).to(torch.int8), s

    xlib = torch.library.Library("_xpu_C", "FRAGMENT")
    libs.append(xlib)
    xlib.define(
        "int8_gemm_w8a8(Tensor a, Tensor a_scale, Tensor? a_zp, Tensor b, "
        "Tensor b_scale, Tensor? b_zp, int group_size, Tensor? bias, "
        "ScalarType out_dtype) -> Tensor"
    )
    xlib.impl(
        "int8_gemm_w8a8",
        lambda a, a_s, a_zp, b, b_s, b_zp, g, bias, dt: (
            (a.float() @ b.float()) * a_s.float().reshape(-1, 1) * b_s.float()
        ).to(dt),
        "CPU",
    )
    xlib._register_fake(
        "int8_gemm_w8a8",
        lambda a, a_s, a_zp, b, b_s, b_zp, g, bias, dt: a.new_empty(
            (a.shape[0], b.shape[1]), dtype=dt
        ),
    )
    xlib.define(
        "int8_dense_w8a8_fused_gemm(Tensor x, Tensor w, Tensor w_scale, "
        "Tensor? bias) -> Tensor"
    )
    xlib.impl(
        "int8_dense_w8a8_fused_gemm",
        lambda x, w, ws, b: x.new_zeros((x.shape[0], w.shape[0])),
        "CPU",
    )
    xlib._register_fake(
        "int8_dense_w8a8_fused_gemm",
        lambda x, w, ws, b: x.new_empty((x.shape[0], w.shape[0])),
    )
    xlib.define(
        "int8_dense_w8a8_gemm(Tensor xq, Tensor xs, Tensor w, Tensor w_scale, "
        "ScalarType out_dtype) -> Tensor"
    )
    xlib.impl(
        "int8_dense_w8a8_gemm",
        lambda xq, xs, w, ws, dt: xq.new_zeros((xq.shape[0], w.shape[0]), dtype=dt),
        "CPU",
    )
    xlib._register_fake(
        "int8_dense_w8a8_gemm",
        lambda xq, xs, w, ws, dt: xq.new_empty((xq.shape[0], w.shape[0]), dtype=dt),
    )
    if not hasattr(torch.ops._C, "dynamic_per_token_scaled_int8_quant"):
        clib = torch.library.Library("_C", "FRAGMENT")
        libs.append(clib)
        clib.define(
            "dynamic_per_token_scaled_int8_quant(Tensor(a!) out, Tensor input, "
            "Tensor(b!) scale) -> ()"
        )

        def quant(out, x, scale):
            q, s = q_rows(x)
            out.copy_(q)
            scale.copy_(s.to(scale.dtype))

        clib.impl("dynamic_per_token_scaled_int8_quant", quant, "CPU")
        clib._register_fake(
            "dynamic_per_token_scaled_int8_quant", lambda out, x, scale: None
        )


def _gdn_core_standin() -> None:
    import torch

    from vllm.utils.torch_utils import direct_register_custom_op

    if hasattr(torch.ops.vllm, "gdn_attention_core_xpu"):
        return

    def core(
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
        projected_states_qkvz: torch.Tensor,
        projected_states_ba: torch.Tensor,
        prefix: str,
    ) -> None:
        core_attn_out.zero_()
        z.zero_()

    direct_register_custom_op(
        op_name="gdn_attention_core_xpu",
        op_func=core,
        mutates_args=["core_attn_out", "z"],
    )


def _build(model_dir: Path, port: int):
    import torch

    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.config.compilation import CompilationMode
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.kernels import linear as kernels_linear
    from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
        XPUInt8ScaledMMLinearKernel,
    )
    from vllm.model_executor.layers.fused_moe.oracle import int_wna16
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        compressed_tensors_moe_wna16 as ct_wna16,
    )
    from vllm.models.qwen4_exp.xpu import model as xpu_model

    mp = pytest.MonkeyPatch()
    # The XPU INT8 linear kernel: its apply is what the engine traces.
    mp.setattr(
        kernels_linear,
        "choose_scaled_mm_linear_kernel",
        lambda *args, **kwargs: XPUInt8ScaledMMLinearKernel,
    )
    mp.setattr(
        XPUInt8ScaledMMLinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    # The routed experts' kernel runs inside the opaque MoE op; a CPU-capable
    # backend builds the layer and its runner.
    emulation = int_wna16.WNA16MoEBackend.EMULATION
    mp.setattr(
        ct_wna16,
        "select_wna16_moe_backend",
        lambda *args, **kwargs: (
            emulation,
            int_wna16.backend_to_kernel_cls(emulation)[0],
        ),
    )
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(model_dir),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=4096,
        ),
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
    )
    # Held open for the process (the trace reads it too).
    _CONTEXTS.append(set_current_vllm_config(vllm_config))
    _CONTEXTS[-1].__enter__()
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="gloo",
    )
    initialize_model_parallel(1, 1)
    text = vllm_config.model_config.hf_text_config
    topk = torch.empty(4096, 2049, dtype=torch.int32)
    layers = torch.nn.ModuleList(
        xpu_model.Qwen4ExpDecoderLayer(
            vllm_config,
            layer_type=layer_type,
            prefix=f"model.layers.{i}",
            topk_indices_buffer=topk,
        )
        for i, layer_type in enumerate(text.layer_types)
    )
    # Checkpoint-shaped values, then the loader's post-load order: the
    # linears' quant methods, then the module hooks (HC paths, folds).
    gen = torch.Generator().manual_seed(0)
    for param in layers.parameters():
        if param.dtype == torch.int8:
            param.data.copy_(
                torch.randint(-127, 128, param.shape, generator=gen, dtype=torch.int8)
            )
        elif param.dtype.is_floating_point:
            values = torch.rand(param.shape, generator=gen) * 0.02 + 0.001
            param.data.copy_(values.to(param.dtype))
    for module in layers.modules():
        method = getattr(module, "quant_method", None)
        if isinstance(module, LinearBase) and method is not None:
            method.process_weights_after_loading(module)
    for module in layers.modules():
        hook = getattr(module, "process_weights_after_loading", None)
        if (
            module is not layers
            and hook is not None
            and not hasattr(module, "quant_method")
        ):
            hook()
    return vllm_config, layers


def _engine_paths(layers) -> None:
    import torch

    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    for layer in layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is not None:
            gdn._forward_method = gdn.forward_xpu
            gdn.gdn_xpu_backend = "sycl"
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "_run_qsa"):
            from vllm.models.qwen4_exp.xpu.ops import qsa_run  # noqa: F401

            attn.qsa_opaque_op = True
        for module in layer.modules():
            if isinstance(module, MoERunner):
                module._forward_entry = (
                    torch.ops.vllm.moe_forward
                    if module._shared_experts is None
                    else torch.ops.vllm.moe_forward_shared
                )


def _trace(vllm_config, layer) -> dict:
    import torch
    from torch._guards import TracingContext

    from vllm.forward_context import set_forward_context

    tokens = 64
    hidden = torch.randn(tokens, 2048, dtype=torch.bfloat16)
    args = (
        hidden,
        torch.arange(tokens),
        hidden.unsqueeze(1).expand(-1, 4, -1).contiguous(),
        torch.randn(tokens, 2048, dtype=torch.bfloat16),
        torch.randn(tokens, 4, dtype=torch.bfloat16),
    )
    for t in args:
        torch._dynamo.mark_dynamic(t, 0)

    def run(h, p, residual, block_output, injection):
        return layer(
            hidden_states=h,
            residual=residual,
            positions=p,
            block_output=block_output,
            injection=injection,
        )

    seen: dict = {}

    class _Captured(Exception):
        pass

    def backend(gm, example_inputs):
        seen["ops"] = sorted(
            {
                str(node.target)
                for node in gm.graph.nodes
                if node.op == "call_function"
                and str(node.target).startswith(("vllm.", "_C.", "_xpu_C."))
            }
        )
        ctx = TracingContext.try_get()
        env = ctx.fake_mode.shape_env if ctx and ctx.fake_mode else None
        seen["guards"] = sorted({str(g.expr) for g in (env.guards if env else [])})
        raise _Captured

    torch._dynamo.reset()
    with set_forward_context(None, vllm_config):
        try:
            torch.compile(run, backend=backend, fullgraph=True)(*args)
        except Exception as exc:
            if "ops" not in seen:
                seen["error"] = f"{type(exc).__name__}: {str(exc)[:3000]}"
    return seen


def _check_layers_trace(model_dir: str, port: str) -> None:
    """Runs in its own process (see the module docstring)."""
    import json

    import torch

    libs: list = []
    _register_kernel_standins(libs)
    vllm_config, layers = _build(Path(model_dir), int(port))
    mp = pytest.MonkeyPatch()
    mp.setattr("vllm.platforms.current_platform.is_xpu", lambda: True)
    import vllm._xpu_ops  # noqa: F401  (imported before the first forward)

    _gdn_core_standin()
    _engine_paths(layers)

    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    hc = layers[3].attn_hyper_connection
    paths = {
        "hc_down": hc.down_path,
        "hc_up_fold": hc._up_fold_reason,
        "hc_down_fold": hc._down_fold_reason,
        "ple_kv": type(layers[1].ple.kv_proj.scheme).__name__,
        "qkv_kernel": type(layers[3].self_attn.qkv_proj.scheme.kernel).__name__,
    }
    results = {"paths": paths}
    for folded in (False, True):
        for module in layers.modules():
            if isinstance(module, MoERunner):
                module._xpu_shared_folded = folded
        for label, index in (("gdn_ple", 1), ("qsa", 3)):
            results[f"{label}_folded{int(folded)}"] = _trace(vllm_config, layers[index])
    print("RESULT " + json.dumps(results))
    assert libs and torch.ops._xpu_C.int8_gemm_w8a8 is not None


def _run(tmp_path: Path) -> dict:
    import json

    model_dir = _model_dir(tmp_path)
    stubs = _stub_xpu_kernels(tmp_path)
    root = Path(__file__).parents[3]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    code = (
        "from tests.models.qwen4_exp.test_xpu_qwen4_compile_int8 import "
        f"_check_layers_trace\n_check_layers_trace({str(model_dir)!r}, '{port}')\n"
    )
    env = {**os.environ, **LEVERS}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), env.get("PYTHONPATH", ""), str(stubs)]
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        timeout=900,
        capture_output=True,
        text=True,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert result.returncode == 0 and lines, (
        result.stderr[-6000:] + result.stdout[-2000:]
    )
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.fixture(scope="module")
def traced(tmp_path_factory) -> dict:
    return _run(tmp_path_factory.mktemp("qwen4_int8"))


def test_the_layers_take_the_served_int8_paths(traced) -> None:
    assert traced["paths"] == {
        "hc_down": "fused_int8",
        "hc_up_fold": "on",
        "hc_down_fold": "on",
        "ple_kv": "CompressedTensorsW8A8Int8",
        "qkv_kernel": "XPUInt8ScaledMMLinearKernel",
    }


@pytest.mark.parametrize("folded", [0, 1])
@pytest.mark.parametrize(
    ("label", "ops"),
    [
        (
            "gdn_ple",
            {
                "vllm.gdn_attention_core_xpu",
                "vllm.moe_forward_shared",
                "vllm.qwen4_exp_ple_short_conv",
                "vllm.qwen4_exp_xpu_ple_lookup",
                "vllm.qwen4_exp_xpu_ple_gate",
                "vllm.qwen4_exp_xpu_hc_norm_q",
                "vllm.qwen4_exp_xpu_hc_combine_then_norm_q",
                "vllm.qwen4_exp_xpu_hc_down_lora_q",
                "vllm.qwen4_exp_xpu_hc_up_mix_q",
                "vllm.xpu_int8_scaled_mm_func",
                "_C.dynamic_per_token_scaled_int8_quant",
            },
        ),
        (
            "qsa",
            {
                "vllm.qwen4_exp_xpu_qsa_run",
                "vllm.moe_forward_shared",
                "vllm.qwen4_exp_xpu_hc_combine_then_norm_q",
                "vllm.qwen4_exp_xpu_hc_down_lora_q",
                "vllm.qwen4_exp_xpu_hc_up_mix_q",
                "vllm.xpu_int8_scaled_mm_func",
                "_C.dynamic_per_token_scaled_int8_quant",
            },
        ),
    ],
)
def test_layer_traces_whole_with_no_row_count_branch(traced, label, ops, folded):
    seen = traced[f"{label}_folded{folded}"]
    assert "error" not in seen, seen.get("error")
    assert ops <= set(seen["ops"]), sorted(ops - set(seen["ops"]))
    # Only equalities between the token-dimension symbols may remain; a
    # comparison with a constant would be a Python branch on the row count.
    assert not [g for g in seen["guards"] if "<" in g or ">" in g], seen["guards"]
