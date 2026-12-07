# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp QSA prefill over the union of a query tile's selected blocks (XPU).

attn2 gathers each query row's own selected K/V (2,048 tokens, ~1 MiB of fp8 a
row) and writes FP32 partials per 32-token tile; nothing is reused across rows,
so a prefill row costs ~52 us at ~4 TFLOP/s. Neighbouring prefill rows share
part of their selection. ``VLLM_XPU_QSA_PREFILL_UNION=1`` (off by default)
sends the prefill rows of a call to the native ``qsa_union_prefill`` op of
vllm-xpu-kernels instead:

1. a tile of ``R`` consecutive rows (``VLLM_XPU_QSA_PREFILL_UNION_TILE``, 4 or
   8) takes the union of its rows' selected 4-token blocks, with one bit per
   (tile row, token of the block); the union is sorted by block id, so the
   order is deterministic;
2. each (tile, KV head) work-group stages the union's K/V in SLM once and runs
   all ``R x heads`` query rows against it with DPAS and an online softmax in
   registers; keys outside a row's own selection are masked, so each row's
   softmax is over exactly its selection (attn2's result up to FP32 order);
3. the epilogue is attn2's: BF16 attention output, then the FP32 sigmoid gate.

K/V bytes per row fall by ``|union| / (R x selection)``; FLOPs rise by
``|union| / selection`` and run on DPAS instead of attn2's ~4 TFLOP/s. A tile
whose union does not fit its workspace runs row by row inside the op (exact,
slower). Decode and the int8-dot launches are unchanged.

``qsa_union_reference`` is a torch emulation of the op (the union, its order,
the 16-token online-softmax steps and the roundings) for CPU tests.
"""

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_HEAD_DIM = 256
# Union entries per tile in the workspace: R x 520 (the indexer gives a row at
# most 512 whole blocks and one open-group block). Must match cap_of<R>() in
# csrc/xpu/sycl/qsa_union_prefill.hpp.
_CAP_PER_ROW = 520
# Prefill rows at/above which the union path is taken (attn2's prefill region).
_DEFAULT_MIN_ROWS = 2048


def union_tile_rows() -> int:
    """Rows of a query tile (``VLLM_XPU_QSA_PREFILL_UNION_TILE``, 4 or 8)."""
    tile = envs.VLLM_XPU_QSA_PREFILL_UNION_TILE
    if tile not in (4, 8):
        raise ValueError(f"VLLM_XPU_QSA_PREFILL_UNION_TILE must be 4 or 8, got {tile}")
    return tile


def qsa_union_workspace_numel(num_rows: int, tile_rows: int) -> int:
    """int32 elements of the union workspace of a call of ``num_rows`` rows."""
    tiles = -(-max(num_rows, 1) // tile_rows)
    cap = tile_rows * _CAP_PER_ROW
    return tiles * (2 * cap + 1)


def _op_available() -> bool:
    return hasattr(torch.ops, "_xpu_C") and hasattr(
        torch.ops._xpu_C, "qsa_union_prefill"
    )


def use_union_prefill(
    num_rows: int,
    use_prefill_config: bool,
    int8_dot: int,
    k_cache: torch.Tensor,
    head_dim: int,
    *,
    op_available: bool | None = None,
) -> bool:
    """Whether a call takes the union path: a pure function of the shapes and
    the switch (graph-capture stable). Prefill calls only."""
    if not envs.VLLM_XPU_QSA_PREFILL_UNION:
        return False
    if not use_prefill_config or num_rows < envs.VLLM_XPU_QSA_PREFILL_UNION_MIN_ROWS:
        return False
    if int8_dot or head_dim != _HEAD_DIM:
        return False
    if k_cache.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.uint8,
        torch.int8,
    ):
        return False
    if k_cache.shape[1] % 4:
        return False
    if op_available is None:
        op_available = _op_available()
    if not op_available:
        logger.warning_once(
            "VLLM_XPU_QSA_PREFILL_UNION=1 but vllm-xpu-kernels has no "
            "qsa_union_prefill op; prefill stays on attn2."
        )
        return False
    return True


_workspace: dict[torch.device, torch.Tensor] = {}


def reserve_qsa_union_workspace(
    device: torch.device | str | None, numel: int
) -> torch.Tensor:
    """The held int32 union workspace of ``device``, at least ``numel``."""
    device = torch.empty(0, device=device).device
    workspace = _workspace.get(device)
    if workspace is not None and workspace.numel() >= numel:
        return workspace
    if workspace is not None:
        logger.warning_once(
            "Qwen4Exp QSA union prefill: the workspace grows past its reserved "
            "size (%d to %d int32); the memory profile did not count the growth.",
            workspace.numel(),
            numel,
        )
    _workspace.pop(device, None)
    workspace = torch.empty(numel, dtype=torch.int32, device=device)
    _workspace[device] = workspace
    return workspace


def reserve_qsa_union_profile_workspace(
    device: torch.device | str | None, max_num_batched_tokens: int | None
) -> torch.Tensor | None:
    """Reserve the union workspace at the scheduler's worst case (the memory
    profile's call). Nothing when the switch is off."""
    if not envs.VLLM_XPU_QSA_PREFILL_UNION:
        return None
    rows = max_num_batched_tokens or 8192
    return reserve_qsa_union_workspace(
        device, qsa_union_workspace_numel(rows, union_tile_rows())
    )


def qsa_sparse_paged_attention_union(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    pth_scales: dict | None = None,
) -> torch.Tensor:
    """Launch the union build and the union attention (one op)."""
    tile_rows = union_tile_rows()
    logger.info_once(
        "Qwen4Exp QSA prefill: union of %d-row query tiles "
        "(VLLM_XPU_QSA_PREFILL_UNION, native qsa_union_prefill).",
        tile_rows,
    )
    workspace = reserve_qsa_union_workspace(
        q.device, qsa_union_workspace_numel(q.shape[0], tile_rows)
    )
    k_scale = v_scale = None
    if pth_scales:
        k_scale = pth_scales["k_scale_ptr"]
        v_scale = pth_scales["v_scale_ptr"]
    torch.ops._xpu_C.qsa_union_prefill(
        out,
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table.to(torch.int32)
        if block_table.dtype != torch.int32
        else block_table,
        token_to_req.to(torch.int32)
        if token_to_req.dtype != torch.int32
        else token_to_req,
        output_gate_view,
        workspace,
        softmax_scale,
        output_scale,
        tile_rows,
        k_scale,
        v_scale,
    )
    return out


# --------------------------------------------------------------------------------------
# torch emulation of the op (CPU tests)
# --------------------------------------------------------------------------------------
def _round(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return x.to(dtype).to(torch.float32)


def qsa_union_build_reference(
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    page_size: int,
    num_pages: int,
    tile_rows: int,
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """Per tile: (ascending physical 4-token block ids, int64 masks with bit
    ``r * 4 + t`` for tile row r taking token t of the block), or None when
    the union passes the capacity (the op then runs the tile row by row)."""
    rows = logical_indices.shape[0]
    width = logical_indices.shape[1] - 1
    num_reqs, table_width = block_table.shape
    cap = tile_rows * _CAP_PER_ROW
    tiles = []
    for t0 in range(0, rows, tile_rows):
        acc: dict[int, int] = {}
        for rr in range(tile_rows):
            row = t0 + rr
            if row >= rows:
                break
            req = int(token_to_req[row])
            if req < 0 or req >= num_reqs:
                continue
            count = min(int(logical_indices[row, width]), width)
            for tok in logical_indices[row, :count].tolist():
                if tok < 0 or tok // page_size >= table_width:
                    continue
                page = int(block_table[req, tok // page_size])
                if page < 0 or page >= num_pages:
                    continue
                phys = page * page_size + tok % page_size
                acc[phys >> 2] = acc.get(phys >> 2, 0) | (1 << (rr * 4 + (phys & 3)))
        if len(acc) > cap:
            tiles.append(None)
            continue
        blocks = sorted(acc)
        tiles.append(
            (
                torch.tensor(blocks, dtype=torch.int64),
                torch.tensor([acc[b] for b in blocks], dtype=torch.int64),
            )
        )
    return tiles


def qsa_union_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    tile_rows: int,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    force_row_by_row: bool = False,
    ignore_row_mask: bool = False,
) -> torch.Tensor:
    """The op's computation in torch, step for step: the tile's union in
    ascending block order, 16-token steps of an online softmax (FP32), Q.K in
    BF16 operands, P rounded to FP16 (fp8 cache) or BF16 before P.V, the int8
    per-token-head scales where the op applies them, then BF16 output and the
    FP32 sigmoid gate. ``ignore_row_mask`` is a mutation for the tests."""
    rows, hq, head_dim = q.shape
    num_pages, page_size, hkv, _ = k_cache.shape
    group = hq // hkv
    is_fp8 = k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
    is_i8 = k_cache.dtype == torch.int8
    pv_dtype = torch.float16 if is_fp8 else torch.bfloat16

    def deq(cache: torch.Tensor) -> torch.Tensor:
        if cache.dtype == torch.uint8:
            cache = cache.view(torch.float8_e4m3fn)
        return cache.to(torch.float32)

    kf = deq(k_cache)
    vf = deq(v_cache)
    if is_fp8:
        kf, vf = _round(kf, torch.bfloat16), _round(vf, torch.float16)
    qf = q.to(torch.float32)
    out = torch.zeros(rows, hq, head_dim, dtype=torch.bfloat16)
    tiles = qsa_union_build_reference(
        logical_indices, block_table, token_to_req, page_size, num_pages, tile_rows
    )
    score_scale = softmax_scale * 1.4426950408889634
    width = logical_indices.shape[1] - 1
    for ti, entry in enumerate(tiles):
        t0 = ti * tile_rows
        nrows = min(tile_rows, rows - t0)
        # token lists of the passes: (physical token, row bits) per token
        passes = []
        if entry is not None and not force_row_by_row:
            blocks, masks = entry
            toks, bits = [], []
            for b, m in zip(blocks.tolist(), masks.tolist()):
                for t in range(4):
                    rb = 0
                    for r in range(nrows):
                        if (m >> (r * 4 + t)) & 1:
                            rb |= 1 << r
                    toks.append(b * 4 + t if rb else -1)
                    bits.append(rb)
            passes.append((toks, bits))
        else:
            for r in range(nrows):
                row = t0 + r
                req = int(token_to_req[row])
                count = min(int(logical_indices[row, width]), width)
                toks, bits = [], []
                if 0 <= req < block_table.shape[0]:
                    for tok in logical_indices[row, :count].tolist():
                        phys = -1
                        if tok >= 0 and tok // page_size < block_table.shape[1]:
                            page = int(block_table[req, tok // page_size])
                            if 0 <= page < num_pages:
                                phys = page * page_size + tok % page_size
                        toks.append(phys)
                        bits.append(1 << r if phys >= 0 else 0)
                passes.append((toks, bits))
        for kvh in range(hkv):
            heads = list(range(kvh * group, (kvh + 1) * group))
            # query rows of the tile: (tile row, head) flattened row-major
            m_rows = [(r, h) for r in range(nrows) for h in heads]
            qm = torch.stack([qf[t0 + r, h] for r, h in m_rows])  # [M, D]
            qm = _round(qm, torch.bfloat16)
            row_of = torch.tensor([r for r, _ in m_rows])
            mrow = torch.full((len(m_rows),), float("-inf"))
            lrow = torch.zeros(len(m_rows))
            acc = torch.zeros(len(m_rows), head_dim)
            for toks, bits in passes:
                n = len(toks)
                for s0 in range(0, n, 16):
                    st = toks[s0 : s0 + 16]
                    sb = bits[s0 : s0 + 16]
                    phys = torch.tensor([max(t, 0) for t in st])
                    ok_tok = torch.tensor([t >= 0 for t in st])
                    pages, offs = phys // page_size, phys % page_size
                    kk = kf[pages, offs, kvh] * ok_tok[:, None]
                    vv = vf[pages, offs, kvh] * ok_tok[:, None]
                    ks = vs = torch.ones(len(st))
                    if is_i8:
                        ks = torch.where(ok_tok, k_scale[pages, offs, kvh], 1.0)
                        vs = torch.where(ok_tok, v_scale[pages, offs, kvh], 1.0)
                    s = qm @ _round(kk, torch.bfloat16).T  # [M, 16]
                    allowed = torch.tensor(
                        [[(b >> int(r)) & 1 == 1 for b in sb] for r in row_of]
                    )
                    if ignore_row_mask:
                        allowed = ok_tok[None, :].expand_as(allowed)
                    s = torch.where(
                        allowed, s * ks[None, :] * score_scale, float("-inf")
                    )
                    mn = torch.maximum(mrow, s.max(dim=1).values)
                    alpha = torch.where(
                        mn == float("-inf"), torch.ones_like(mn), torch.exp2(mrow - mn)
                    )
                    mrow = mn
                    lrow = lrow * alpha
                    acc = acc * alpha[:, None]
                    p = torch.where(
                        (mrow[:, None] == float("-inf")) | (s == float("-inf")),
                        torch.zeros_like(s),
                        torch.exp2(s - mrow[:, None]),
                    )
                    lrow = lrow + p.sum(dim=1)
                    pw = p * vs[None, :] if is_i8 else p
                    acc = acc + _round(pw, pv_dtype) @ _round(vv, pv_dtype)
            inv = torch.where(
                lrow > 0, output_scale / lrow.clamp_min(1e-20), torch.zeros_like(lrow)
            )
            o = _round(acc * inv[:, None], torch.bfloat16)
            for i, (r, h) in enumerate(m_rows):
                g = output_gate_view[t0 + r, h].to(torch.float32)
                out[t0 + r, h] = (o[i] * torch.sigmoid(g)).to(torch.bfloat16)
    return out


__all__ = [
    "qsa_sparse_paged_attention_union",
    "qsa_union_build_reference",
    "qsa_union_reference",
    "qsa_union_workspace_numel",
    "reserve_qsa_union_profile_workspace",
    "reserve_qsa_union_workspace",
    "union_tile_rows",
    "use_union_prefill",
]
