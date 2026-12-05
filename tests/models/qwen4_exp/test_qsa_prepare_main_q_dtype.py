# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The main-attention Q dtype the fused QSA prepare hands to the attention.

``Qwen4ExpQSAImpl.attend`` takes Q in the layer's ``q_dtype``: FP8-e4m3 with an
FP8 cache, BF16 otherwise, int8 per-token-head included (its kernels widen the
int8 K/V, or quantize Q themselves for the int8 dot). The fused prepare must
return that dtype. Runs the prepare kernel on CPU tensors in the Triton
interpreter, in a child process (``TRITON_INTERPRET=1`` is read at import), and
imports nothing beyond the prepare op, so it collects without the model's
vision dependencies.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from vllm.triton_utils import HAS_TRITON

HD = 256


def _run_prepare(cache: torch.Tensor, pth: bool, nkv: int):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

    torch.manual_seed(nkv)
    T, HQI, DI, MHQ, page, nb = 9, 4, 128, 6 * nkv, 16, 3
    q = torch.randn(T, HQI * DI, dtype=torch.bfloat16)
    k = torch.randn(T, DI, dtype=torch.bfloat16)
    positions = torch.arange(T, dtype=torch.int64) + 5
    cos_sin = torch.randn(64, DI // 2, dtype=torch.float32)
    main_qkv = (torch.randn(T, 2 * (MHQ + nkv) * HD) * 2).to(torch.bfloat16)
    w = torch.randn(2, HD, dtype=torch.bfloat16) * 0.2
    slots = torch.randperm(nb * page)[:T]
    slots[-1] = -1
    return qsa_prepare(
        q,
        k,
        positions,
        cos_sin,
        torch.zeros(DI, dtype=torch.bfloat16),
        torch.zeros(DI, dtype=torch.bfloat16),
        1e-6,
        torch.empty(T, HQI, DI, dtype=torch.bfloat16),
        torch.zeros(2, 4, DI, dtype=torch.bfloat16),
        torch.full((T,), -1, dtype=torch.int64),
        torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([0, T], dtype=torch.int32),
        positions.clone(),
        torch.zeros(2, 4, DI, dtype=torch.bfloat16),
        torch.full((T,), -1, dtype=torch.int64),
        torch.zeros(0, 2, dtype=torch.int32),
        compress_ratio=4,
        mrope_section=None,
        rope_pos_offset=None,
        main_qkv=main_qkv,
        main_q_norm_weight=w[0],
        main_k_norm_weight=w[1],
        main_eps=1e-6,
        main_kv_cache=cache,
        main_slot_mapping=slots,
        main_k_scale=1.0,
        main_v_scale=1.0,
        main_kv_pth=pth,
    )


def _child_int8_pth_q_is_bf16(nkv: int) -> None:
    nb, page, half = 3, 16, HD + 4
    bf16 = torch.zeros(nb, nkv, page, 2 * HD, dtype=torch.bfloat16).transpose(1, 2)
    i8 = torch.zeros(nb, nkv, page, 2 * half, dtype=torch.int8).transpose(1, 2)
    q16, g16 = _run_prepare(bf16, False, nkv)
    q8, g8 = _run_prepare(i8, True, nkv)
    assert q16.dtype == torch.bfloat16
    # The layer's q_dtype for an int8 per-token-head cache.
    assert q8.dtype == torch.bfloat16, q8.dtype
    assert torch.equal(q16, q8) and torch.equal(g16, g8)


def _child_fp8_q_is_fp8(nkv: int) -> None:
    nb, page = 3, 16
    raw = torch.zeros(nb, nkv, page, 2 * HD, dtype=torch.uint8).transpose(1, 2)
    q8, _ = _run_prepare(raw.view(torch.float8_e4m3fn), False, nkv)
    assert q8.dtype == torch.float8_e4m3fn, q8.dtype


def _in_interpreter(call: str) -> None:
    root = Path(__file__).parents[3]
    mod = "tests.models.qwen4_exp.test_qsa_prepare_main_q_dtype"
    code = f"import {mod} as t\nt.{call}\n"
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=root,
        env={**os.environ, "TRITON_INTERPRET": "1"},
        timeout=900,
    )


requires_triton = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")


@requires_triton
@pytest.mark.parametrize("nkv", [1, 2])
def test_fused_prepare_int8_pth_returns_bf16_q(nkv: int) -> None:
    _in_interpreter(f"_child_int8_pth_q_is_bf16({nkv})")


@requires_triton
def test_fused_prepare_fp8_returns_fp8_q() -> None:
    _in_interpreter("_child_fp8_q_is_fp8(1)")
