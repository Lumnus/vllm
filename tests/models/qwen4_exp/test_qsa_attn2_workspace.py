# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU attn2 partials workspace is bounded and reserved by the memory profile.

The memory profile run has no attention metadata, so attn2 never runs in it. A
per-call workspace is then invisible to the profile, and the KV cache takes the
memory a mid-sized prefill (up to 2,047 rows on the decode launch, one chunk)
needs at its first call: ~1 GiB per card at 8 query heads of 256 over a 2,048
selection. The workspace must be bounded per call and held from the profile on.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.models.qwen4_exp.xpu.ops import qsa_attn2

MB = 1024 * 1024
# The shape that ran out of memory: TP2 of 16 query heads over 2 KV heads,
# head_dim 256, a 2,048-token selection, 4,096 batched tokens.
HEADS, HEAD_DIM, SELECTION, MAX_TOKENS = 8, 256, 2048, 4096


class _AllocationLog:
    """Records every torch.empty request, in bytes."""

    def __init__(self, monkeypatch):
        self.sizes: list[int] = []
        real_empty = torch.empty

        def empty(*size, dtype=None, **kwargs):
            out = real_empty(*size, dtype=dtype, **kwargs)
            self.sizes.append(out.nbytes)
            return out

        monkeypatch.setattr(torch, "empty", empty)

    def large(self, floor: int = MB) -> list[int]:
        return [s for s in self.sizes if s >= floor]


@pytest.fixture(autouse=True)
def _fresh_workspace(monkeypatch):
    if hasattr(qsa_attn2, "_workspace"):
        monkeypatch.setattr(qsa_attn2, "_workspace", {})


@pytest.fixture
def kernels(monkeypatch):
    """Stand-ins for the two kernels, recording (grid, args) per launch."""
    tile, merge = MagicMock(), MagicMock()
    monkeypatch.setattr(qsa_attn2, "_qsa_attn2_tile_kernel", tile)
    monkeypatch.setattr(qsa_attn2, "_qsa_attn2_merge_kernel", merge)
    return SimpleNamespace(tile=tile, merge=merge)


def _launches(kernel: MagicMock) -> list[tuple[tuple, tuple]]:
    grids = [c.args[0] for c in kernel.__getitem__.call_args_list]
    calls = [c.args for c in kernel.__getitem__.return_value.call_args_list]
    assert len(grids) == len(calls)
    return list(zip(grids, calls))


def _call(rows: int, use_prefill_config: bool, selection: int = SELECTION) -> None:
    q = torch.zeros(rows, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    k_cache = torch.zeros(4, 64, 1, HEAD_DIM, dtype=torch.bfloat16)
    qsa_attn2.qsa_sparse_paged_attention_attn2(
        q,
        k_cache,
        k_cache.clone(),
        torch.zeros(rows, selection + 1, dtype=torch.int32),
        torch.zeros(1, 4, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        use_prefill_config,
        torch.empty_like(q),
        torch.zeros_like(q),
        HEAD_DIM**-0.5,
        1.0,
        8,
    )


@pytest.mark.parametrize("rows", [1992, 2047, 4096])
@pytest.mark.parametrize("use_prefill_config", [True, False])
def test_partials_are_bounded_by_the_prefill_chunk(kernels, rows, use_prefill_config):
    """Reproduces the out-of-memory shape: 1,992 prefill rows took the decode
    launch in one chunk, a 996 MiB partials allocation."""
    _call(rows, use_prefill_config)
    bound = qsa_attn2._PREFILL.row_chunk
    covered = 0
    for (grid, args), (merge_grid, merge_args) in zip(
        _launches(kernels.tile), _launches(kernels.merge)
    ):
        partial_output, partial_lse, launch_rows = args[6], args[7], args[20]
        assert grid[0] == merge_grid[0] == launch_rows <= bound
        assert merge_args[0] is partial_output and merge_args[1] is partial_lse
        num_tiles = partial_output.shape[0]
        assert partial_output.numel() <= num_tiles * bound * HEADS * HEAD_DIM
        assert partial_lse.numel() <= num_tiles * bound * HEADS
        covered += launch_rows
    assert covered == rows


def test_worst_case_workspace_of_the_pair_def():
    """The bytes the profile reserves for the TP2 def: 64 tiles of 32 over the
    2,048 selection, 512 rows, 8 heads, 256 + 1 FP32 values per head."""
    numel = qsa_attn2.qsa_attn2_workspace_numel(MAX_TOKENS, HEADS, HEAD_DIM, SELECTION)
    assert numel * 4 == 64 * 512 * 8 * 257 * 4 == 269_484_032
    # A smaller batch budget reserves only what its rows need.
    assert qsa_attn2.qsa_attn2_workspace_numel(16, HEADS, HEAD_DIM, SELECTION) == (
        64 * 16 * 8 * 257
    )


def test_reserve_is_idempotent_and_grows_only_when_needed():
    first = qsa_attn2.reserve_qsa_attn2_workspace("cpu", 1000)
    assert qsa_attn2.reserve_qsa_attn2_workspace("cpu", 10) is first
    grown = qsa_attn2.reserve_qsa_attn2_workspace("cpu", 2000)
    assert grown.numel() == 2000 and grown is not first
    # One workspace per device is held.
    assert list(qsa_attn2._workspace.values()) == [grown]


@pytest.mark.parametrize("use_prefill_config", [True, False])
def test_calls_allocate_nothing_after_the_profile(
    kernels, monkeypatch, use_prefill_config
):
    reserved = qsa_attn2.reserve_qsa_attn2_workspace(
        "cpu",
        qsa_attn2.qsa_attn2_workspace_numel(MAX_TOKENS, HEADS, HEAD_DIM, SELECTION),
    )
    log = _AllocationLog(monkeypatch)
    for rows in (1, 4, 33, 511, 512, 513, 1992, 2047, 2048, MAX_TOKENS):
        _call(rows, use_prefill_config)
    # No per-call partials, nothing for the KV cache to take.
    assert log.large() == []
    assert qsa_attn2._workspace[reserved.device] is reserved
    base, end = reserved.data_ptr(), reserved.data_ptr() + reserved.nbytes
    for _, args in _launches(kernels.tile):
        for partial in (args[6], args[7]):
            assert base <= partial.data_ptr()
            assert partial.data_ptr() + partial.nbytes <= end


def test_profile_reservation_covers_the_scheduler_limits():
    held = qsa_attn2.reserve_qsa_attn2_profile_workspace(
        "cpu", MAX_TOKENS, HEADS, HEAD_DIM, SELECTION
    )
    assert held.nbytes == 269_484_032
    # No scheduler limit known: the full launch bound.
    qsa_attn2._workspace.clear()
    held = qsa_attn2.reserve_qsa_attn2_profile_workspace(
        "cpu", None, HEADS, HEAD_DIM, SELECTION
    )
    assert held.nbytes == 269_484_032
    # A small batch budget: only its rows.
    qsa_attn2._workspace.clear()
    held = qsa_attn2.reserve_qsa_attn2_profile_workspace(
        "cpu", 64, HEADS, HEAD_DIM, SELECTION
    )
    assert held.numel() == 64 * 64 * HEADS * (HEAD_DIM + 1)


def _owner():
    # The owner module imports the Qwen VL processors, which need torchvision;
    # the CPU harness venv has none, so these run where the engine runs.
    pytest.importorskip("torchvision")
    # The model module first: the owner and the model import each other.
    from vllm.models.qwen4_exp.nvidia import model as _model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia import qsa as owner

    return owner


def test_profile_run_reserves_the_workspace(monkeypatch):
    """The QSA owner's dummy-run branch holds the attn2 workspace at its worst
    case on XPU, beside the prefill scratch."""
    owner = _owner()

    monkeypatch.setattr(
        owner, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    monkeypatch.setattr(owner, "reserve_qsa_prefill_scratch", lambda *a, **k: None)
    monkeypatch.setattr(owner.current_platform, "is_xpu", lambda: True)
    cfg = SimpleNamespace(
        speculative_config=None,
        scheduler_config=SimpleNamespace(
            max_num_seqs=4, max_num_batched_tokens=MAX_TOKENS
        ),
        cache_config=SimpleNamespace(block_size=64),
        model_config=SimpleNamespace(max_model_len=4096),
    )
    monkeypatch.setattr(owner, "get_current_vllm_config_or_none", lambda: cfg)
    layer = SimpleNamespace(
        indexer=SimpleNamespace(compress_ratio=4),
        flashinfer_qsa_supported=False,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        topk_indices_buffer=torch.empty(1, SELECTION + 1, dtype=torch.int32),
    )
    output = torch.ones(2, HEADS * HEAD_DIM)
    owner.Qwen4ExpQSAAttention._run_qsa(
        layer, None, None, None, None, None, output, None, None
    )
    held = qsa_attn2._workspace[output.device]
    assert held.numel() == qsa_attn2.qsa_attn2_workspace_numel(
        MAX_TOKENS, HEADS, HEAD_DIM, SELECTION
    )
    assert not output.any()


def test_profile_run_reserves_nothing_off_xpu(monkeypatch):
    owner = _owner()

    monkeypatch.setattr(
        owner, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    monkeypatch.setattr(owner, "reserve_qsa_prefill_scratch", lambda *a, **k: None)
    monkeypatch.setattr(owner.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(owner, "get_current_vllm_config_or_none", lambda: None)
    layer = SimpleNamespace(
        indexer=SimpleNamespace(compress_ratio=4),
        flashinfer_qsa_supported=False,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        topk_indices_buffer=torch.empty(1, SELECTION + 1, dtype=torch.int32),
    )
    owner.Qwen4ExpQSAAttention._run_qsa(
        layer, None, None, None, None, None, torch.ones(2), None, None
    )
    assert qsa_attn2._workspace == {}
