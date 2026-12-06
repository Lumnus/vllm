# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen4 QSA transaction as one opaque op, for torch.compile on XPU.

With ``VLLM_XPU_QWEN4_COMPILE=1`` the QSA owner calls this op instead of
``_run_qsa``. Dynamo then records one graph node per QSA layer, and the
piecewise backend splits there (``CompilationConfig.set_splitting_ops_for_v1``
lists it), instead of tracing into the indexer, the top-k and the sparse
attention, which read the step's metadata from the forward context and branch
on it in Python. Traced into, the profile run's branch (no metadata: zero the
output) would be baked into the graph.
"""

import torch

from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

QSA_RUN_OP = "qwen4_exp_xpu_qsa_run"


def qwen4_exp_xpu_qsa_run(
    projected_qk: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    value: torch.Tensor | None,
    output: torch.Tensor,
    output_gate: torch.Tensor | None,
    qkv: torch.Tensor,
    layer_name: str,
) -> None:
    """Run the layer's QSA transaction (state, KV update, select, attend)."""
    layer = get_forward_context().no_compile_layers[layer_name]
    run = getattr(layer, "_run_qsa", None)
    if run is None:
        raise TypeError(f"{layer_name} is not a Qwen4 QSA owner")
    run(projected_qk, positions, query, key, value, output, output_gate, qkv)


direct_register_custom_op(
    op_name=QSA_RUN_OP,
    op_func=qwen4_exp_xpu_qsa_run,
    mutates_args=["output"],
)
