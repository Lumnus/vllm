# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA union prefill (VLLM_XPU_QSA_PREFILL_UNION) on CPU.

``qsa_union_reference`` emulates the native op step for step (the tile's union
in block order, 16-token online-softmax steps, the operand roundings). Here it
is checked against attn2's contract, computed independently per row (the
reference test_qsa_attn2.py holds attn2 to): softmax over the row's own
selection, BF16 output, FP32 sigmoid gate. The op itself runs on a SYCL CPU
device in vllm-xpu-kernels (tests/sycl_cpu/qsa_union_prefill_cpu_test.cpp);
on a card, test_qsa_reference.py with the switch on.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.models.qwen4_exp.xpu.ops import qsa_union
from vllm.models.qwen4_exp.xpu.ops.qsa_union import (
    qsa_union_build_reference,
    qsa_union_reference,
    qsa_union_workspace_numel,
    use_union_prefill,
)

HEAD_DIM, PAGE, PAGES, TABLE_WIDTH = 256, 32, 48, 12


def _inputs(
    kv: str, group: int, hkv: int, seed: int, width: int = 67
) -> SimpleNamespace:
    """Three requests in one call (tiles straddle them), indexer-shaped
    selections (whole aligned 4-token blocks + the open-group tail) that
    neighbours partly share, a hole, a bad page and an empty row."""
    g = torch.Generator().manual_seed(seed)
    hq = group * hkv
    ctx = [300, 220, 150]
    nrow = [7, 6, 5]
    rows = sum(nrow)
    q = torch.randn(rows, hq, HEAD_DIM, generator=g).to(torch.bfloat16)
    gate = (3 * torch.randn(rows, hq, HEAD_DIM, generator=g)).to(torch.bfloat16)
    k_scale = v_scale = None
    if kv == "bf16":
        k = torch.randn(PAGES, PAGE, hkv, HEAD_DIM, generator=g).to(torch.bfloat16)
        v = torch.randn(PAGES, PAGE, hkv, HEAD_DIM, generator=g).to(torch.bfloat16)
    elif kv == "fp8":
        k = torch.randn(PAGES, PAGE, hkv, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
        v = torch.randn(PAGES, PAGE, hkv, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
    else:
        k = torch.randint(
            -127, 128, (PAGES, PAGE, hkv, HEAD_DIM), generator=g, dtype=torch.int8
        )
        v = torch.randint(
            -127, 128, (PAGES, PAGE, hkv, HEAD_DIM), generator=g, dtype=torch.int8
        )
        k_scale = 0.002 + 0.004 * torch.rand(PAGES, PAGE, hkv, generator=g)
        v_scale = 0.002 + 0.004 * torch.rand(PAGES, PAGE, hkv, generator=g)
    perm = torch.randperm(PAGES, generator=g)
    table = torch.full((3, TABLE_WIDTH), -1, dtype=torch.int32)
    used = 0
    for r, c in enumerate(ctx):
        n = -(-c // PAGE)
        table[r, :n] = perm[used : used + n].to(torch.int32)
        used += n
    table[1, 2] = PAGES + 5  # bad page
    budget = (width - 3) // 4
    indices = torch.full((rows, width + 1), -1, dtype=torch.int32)
    token_to_req = torch.empty(rows, dtype=torch.int32)
    row = 0
    for r, (c, n) in enumerate(zip(ctx, nrow)):
        for i in range(n):
            pos = c - n + i
            token_to_req[row] = r
            visible = (pos + 1) // 4
            # neighbours in threes share a block ranking
            rank = torch.randperm(
                visible,
                generator=torch.Generator().manual_seed(seed * 7 + r * 31 + i // 3),
            )
            blocks = rank[: min(visible, budget)]
            blocks = blocks[torch.randperm(blocks.numel(), generator=g)]
            tokens = (blocks[:, None] * 4 + torch.arange(4)).flatten().tolist()
            tokens += list(range(visible * 4, pos + 1))
            if row == 4:
                tokens = []
            if row == 6 and tokens:
                tokens[1] = -1
            indices[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
            indices[row, width] = len(tokens)
            row += 1
    return SimpleNamespace(
        q=q,
        gate=gate,
        k=k,
        v=v,
        k_scale=k_scale,
        v_scale=v_scale,
        table=table,
        token_to_req=token_to_req,
        indices=indices,
        width=width,
    )


def _attn2_contract(
    x: SimpleNamespace, softmax_scale: float, output_scale: float
) -> torch.Tensor:
    """Per row, per head: softmax over the row's own valid selection; BF16
    output, then the FP32 sigmoid gate (attn2's merge)."""
    rows, hq, _ = x.q.shape
    hkv = x.k.shape[2]
    group = hq // hkv
    kf = x.k.to(torch.float32)
    vf = x.v.to(torch.float32)
    out = torch.zeros(rows, hq, HEAD_DIM)
    for row in range(rows):
        count = min(int(x.indices[row, x.width]), x.width)
        tokens = x.indices[row, :count].long()
        tokens = tokens[tokens >= 0]
        tokens = tokens[tokens // PAGE < TABLE_WIDTH]
        pages = x.table[int(x.token_to_req[row]), tokens // PAGE].long()
        ok = (pages >= 0) & (pages < PAGES)
        tokens, pages = tokens[ok], pages[ok]
        for h in range(hq):
            kvh = h // group
            if tokens.numel():
                keys = kf[pages, tokens % PAGE, kvh]
                values = vf[pages, tokens % PAGE, kvh]
                scores = x.q[row, h].float() @ keys.T
                if x.k_scale is not None:
                    scores = scores * x.k_scale[pages, tokens % PAGE, kvh]
                    values = values * x.v_scale[pages, tokens % PAGE, kvh][:, None]
                p = torch.softmax(scores * softmax_scale, -1)
                o = (p @ values) * output_scale
            else:
                o = torch.zeros(HEAD_DIM)
            gate = torch.sigmoid(x.gate[row, h].float())
            out[row, h] = o.to(torch.bfloat16).float() * gate
    return out


def _run(x: SimpleNamespace, tile_rows: int, **kw) -> torch.Tensor:
    return qsa_union_reference(
        x.q,
        x.k,
        x.v,
        x.indices,
        x.table,
        x.token_to_req,
        x.gate,
        HEAD_DIM**-0.5,
        0.75,
        tile_rows,
        k_scale=x.k_scale,
        v_scale=x.v_scale,
        **kw,
    )


CASES = [
    ("bf16", 4, 8, 1),  # Qwen4 TP2
    ("bf16", 8, 8, 1),
    ("fp8", 8, 8, 1),
    ("fp8", 4, 4, 2),  # Qwen4 TP1 shape: two KV heads
    ("int8", 8, 12, 1),  # QFN TP2
    ("int8", 4, 6, 1),  # QFN TP4
]


@pytest.mark.parametrize("kv,tile_rows,group,hkv", CASES)
def test_union_emulation_matches_attn2_contract(kv, tile_rows, group, hkv):
    x = _inputs(kv, group, hkv, seed=11 + tile_rows + group)
    got = _run(x, tile_rows).float()
    ref = _attn2_contract(x, HEAD_DIM**-0.5, 0.75)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
    # the empty row is exactly zero (attn2 writes 0 * sigmoid(gate))
    assert torch.count_nonzero(got[4]) == 0


@pytest.mark.parametrize("kv,tile_rows,group,hkv", CASES[:3])
def test_row_by_row_fallback_matches_union(kv, tile_rows, group, hkv):
    """The op's overflow path (one pass per row) gives the union's result up to
    FP32 order."""
    x = _inputs(kv, group, hkv, seed=5)
    a = _run(x, tile_rows).float()
    b = _run(x, tile_rows, force_row_by_row=True).float()
    torch.testing.assert_close(a, b, rtol=1e-2, atol=1e-2)


def test_mutation_row_mask_is_load_bearing():
    """Mutation control: attending the whole union (no per-row mask) must fail
    the contract check."""
    x = _inputs("bf16", 8, 8, seed=3)
    got = _run(x, 8, ignore_row_mask=True).float()
    ref = _attn2_contract(x, HEAD_DIM**-0.5, 0.75)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


def test_union_build_is_sorted_masked_and_shared():
    x = _inputs("bf16", 8, 1, seed=9)
    tiles = qsa_union_build_reference(
        x.indices, x.table, x.token_to_req, PAGE, PAGES, 4
    )
    assert len(tiles) == -(-x.q.shape[0] // 4)
    for t, entry in enumerate(tiles):
        assert entry is not None
        blocks, masks = entry
        assert torch.all(blocks[1:] > blocks[:-1])  # strictly ascending
        assert torch.all(masks > 0) and torch.all(masks < 2**16)
        # each row's bits count equals its valid selected tokens
        for rr in range(4):
            row = t * 4 + rr
            if row >= x.q.shape[0]:
                break
            bits = sum(bin((int(m) >> (rr * 4)) & 0xF).count("1") for m in masks)
            count = min(int(x.indices[row, x.width]), x.width)
            toks = x.indices[row, :count]
            toks = toks[toks >= 0]
            pages = x.table[int(x.token_to_req[row]), (toks // PAGE).long()]
            assert bits == int(((pages >= 0) & (pages < PAGES)).sum())
    # neighbours share blocks: the union is smaller than the sum of selections
    sizes = [e[0].numel() for e in tiles if e is not None]
    per_row = [
        (min(int(x.indices[r, x.width]), x.width) + 3) // 4 for r in range(x.q.shape[0])
    ]
    assert sum(sizes) < sum(per_row)


def test_overflow_marks_tile():
    x = _inputs("bf16", 8, 1, seed=2)
    with patch.object(qsa_union, "_CAP_PER_ROW", 2):
        tiles = qsa_union_build_reference(
            x.indices, x.table, x.token_to_req, PAGE, PAGES, 4
        )
    assert any(e is None for e in tiles)


def test_workspace_numel():
    assert qsa_union_workspace_numel(4224, 4) == 1056 * (2 * 4 * 520 + 1)
    assert qsa_union_workspace_numel(4224, 8) == 528 * (2 * 8 * 520 + 1)
    assert qsa_union_workspace_numel(5, 8) == 1 * (2 * 8 * 520 + 1)


def _k(dtype=torch.float8_e4m3fn, page=2112):
    return torch.empty(2, page, 1, HEAD_DIM, dtype=dtype)


def test_switch_gating(monkeypatch):
    monkeypatch.delenv("VLLM_XPU_QSA_PREFILL_UNION", raising=False)
    assert not use_union_prefill(4224, True, 0, _k(), HEAD_DIM, op_available=True)
    monkeypatch.setenv("VLLM_XPU_QSA_PREFILL_UNION", "1")
    assert use_union_prefill(4224, True, 0, _k(), HEAD_DIM, op_available=True)
    assert use_union_prefill(2048, True, 0, _k(torch.int8), HEAD_DIM, op_available=True)
    assert use_union_prefill(
        2048, True, 0, _k(torch.bfloat16), HEAD_DIM, op_available=True
    )
    # decode calls, small prefills, the int8 dot, other head dims, odd pages
    assert not use_union_prefill(4224, False, 0, _k(), HEAD_DIM, op_available=True)
    assert not use_union_prefill(2047, True, 0, _k(), HEAD_DIM, op_available=True)
    assert not use_union_prefill(
        4224, True, 1, _k(torch.int8), HEAD_DIM, op_available=True
    )
    assert not use_union_prefill(4224, True, 0, _k(), 128, op_available=True)
    assert not use_union_prefill(
        4224, True, 0, _k(page=18), HEAD_DIM, op_available=True
    )
    # no op in the installed kernels: attn2
    assert not use_union_prefill(4224, True, 0, _k(), HEAD_DIM, op_available=False)
    monkeypatch.setenv("VLLM_XPU_QSA_PREFILL_UNION_MIN_ROWS", "64")
    assert use_union_prefill(64, True, 0, _k(), HEAD_DIM, op_available=True)
    monkeypatch.setenv("VLLM_XPU_QSA_PREFILL_UNION", "0")
    assert not use_union_prefill(4224, True, 0, _k(), HEAD_DIM, op_available=True)


def test_tile_env(monkeypatch):
    monkeypatch.setenv("VLLM_XPU_QSA_PREFILL_UNION_TILE", "8")
    assert qsa_union.union_tile_rows() == 8
    monkeypatch.setenv("VLLM_XPU_QSA_PREFILL_UNION_TILE", "16")
    with pytest.raises(ValueError):
        qsa_union.union_tile_rows()


def test_profile_reserve_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_XPU_QSA_PREFILL_UNION", raising=False)
    assert qsa_union.reserve_qsa_union_profile_workspace("cpu", 4224) is None
    monkeypatch.setenv("VLLM_XPU_QSA_PREFILL_UNION", "1")
    ws = qsa_union.reserve_qsa_union_profile_workspace("cpu", 4224)
    assert ws.dtype == torch.int32 and ws.numel() == qsa_union_workspace_numel(4224, 4)
    qsa_union._workspace.clear()


def test_xpu_dispatch_routes_prefill_to_union(monkeypatch):
    """The XPU branch of the split-K entry sends a union call to the union
    launcher and nothing to attn2; a decode call goes to attn2."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.models.qwen4_exp.xpu.ops import qsa_attn2

    calls = []
    monkeypatch.setenv("VLLM_XPU_QSA_PREFILL_UNION", "1")
    monkeypatch.setattr(qsa_union, "_op_available", lambda: True)
    monkeypatch.setattr(
        qsa_union,
        "qsa_sparse_paged_attention_union",
        lambda *a, **k: calls.append("union") or a[6],
    )
    monkeypatch.setattr(
        qsa_attn2,
        "qsa_sparse_paged_attention_attn2",
        lambda *a, **k: calls.append("attn2") or a[7],
    )
    monkeypatch.setattr(qsa_ops.current_platform, "is_xpu", lambda: True)
    rows = 2048
    q = torch.empty(rows, 8, HEAD_DIM, dtype=torch.bfloat16)
    k = torch.empty(2, 2112, 1, HEAD_DIM, dtype=torch.float8_e4m3fn)
    idx = torch.empty(rows, 2052, dtype=torch.int32)
    table = torch.zeros(1, 2, dtype=torch.int32)
    t2r = torch.zeros(rows, dtype=torch.int32)
    out = torch.empty_like(q)
    for prefill in (True, False):
        qsa_ops._qsa_sparse_paged_splitk(
            q,
            k,
            k,
            idx,
            table,
            t2r,
            prefill,
            out,
            out,
            1.0,
            1.0,
            {},
            valid_counts=None,
        )
    assert calls == ["union", "attn2"]
