# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_XPU_QWEN4_COMPILE: Qwen4 on XPU keeps torch.compile, on CPU.

Without the switch the Qwen4 architectures default to breakable graphs, which
set the compilation mode to NONE: the whole forward runs eagerly outside the
captured decode sizes, prefill included. With it they keep VLLM_COMPILE, and the
QSA transaction runs as one opaque splitting op, so Dynamo traces the layer
around it. Traced into instead, the QSA body's profile-run branch (no metadata:
zero the output) is what lands in the graph.

The traces here run over the real ``Qwen4ExpDecoderLayer.forward``, the real
QSA owner's ``forward``, the real PLE ``forward`` and the real XPU
hyper-connection modules (their ops trace through their fake kernels); the
GDN mixer and the MoE are stubs. A card proves the kernels, the GDN and MoE
paths under Inductor, and the token compare against eager.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import fx, nn

from vllm.compilation.backends import split_graph
from vllm.config.compilation import CompilationConfig, CompilationMode
from vllm.config.vllm import (
    _QWEN4_EXP_ARCHITECTURES,
    VllmConfig,
    default_breakable_cudagraph_architectures,
    qwen4_xpu_compile,
)
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear

# nvidia.qsa and nvidia.model import each other: the model loads first.
from vllm.models.qwen4_exp.nvidia import model as nvidia_model  # noqa: F401
from vllm.models.qwen4_exp.nvidia import qsa as qsa_module
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
from vllm.models.qwen4_exp.xpu.hyperconnection import HyperConnection
from vllm.models.qwen4_exp.xpu.model import Qwen4ExpDecoderLayer, Qwen4ExpPLE
from vllm.models.qwen4_exp.xpu.ops import qsa_run

QSA_OP = "vllm::qwen4_exp_xpu_qsa_run"
SWITCH = "VLLM_XPU_QWEN4_COMPILE"

HC, N_EMBD, LOWRANK, EPS, TOKENS = 4, 32, 12, 1e-6, 5
NH, NKV, HD, IQK = 2, 1, 8, 12
Q_SIZE, KV_SIZE = NH * HD, NKV * HD
QSA_NAME = "model.layers.1.self_attn.attn"
PLE_NAME = "model.layers.0.ple"


@pytest.fixture(autouse=True)
def _no_tp(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)


def _platform(monkeypatch: pytest.MonkeyPatch, xpu: bool) -> None:
    monkeypatch.setattr("vllm.platforms.current_platform.is_xpu", lambda: xpu)
    monkeypatch.setattr("vllm.platforms.current_platform.is_cuda", lambda: not xpu)
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: False)
    default_breakable_cudagraph_architectures.cache_clear()


@pytest.fixture(autouse=True)
def _clear_arch_cache():
    yield
    default_breakable_cudagraph_architectures.cache_clear()


def _switch(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    if on:
        monkeypatch.setenv(SWITCH, "1")
    else:
        monkeypatch.delenv(SWITCH, raising=False)


# ---------------------------------------------------------------------------
# Config: the breakable-graph default and the splitting ops
# ---------------------------------------------------------------------------


def _config(arch: str) -> SimpleNamespace:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[arch], hf_text_config=None),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(host_experts_on=lambda: False)
        ),
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
    )
    cfg._uses_breakable_cudagraph_by_default = lambda: (
        VllmConfig._uses_breakable_cudagraph_by_default(cfg)
    )
    return cfg


@pytest.mark.parametrize("arch", sorted(_QWEN4_EXP_ARCHITECTURES))
def test_switch_unset_keeps_the_breakable_default(monkeypatch, arch) -> None:
    """The base behaviour: a Qwen4 body on XPU goes eager (mode NONE)."""
    _platform(monkeypatch, xpu=True)
    _switch(monkeypatch, on=False)
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    cfg = _config(arch)
    assert VllmConfig._maybe_enable_breakable_cudagraph(cfg) is True
    assert cfg.compilation_config.mode == CompilationMode.NONE


@pytest.mark.parametrize("arch", sorted(_QWEN4_EXP_ARCHITECTURES))
def test_switch_keeps_torch_compile_for_qwen4_on_xpu(monkeypatch, arch) -> None:
    _platform(monkeypatch, xpu=True)
    _switch(monkeypatch, on=True)
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    cfg = _config(arch)
    assert VllmConfig._maybe_enable_breakable_cudagraph(cfg) is False
    assert cfg.compilation_config.mode == CompilationMode.VLLM_COMPILE


def test_explicit_breakable_setting_still_wins(monkeypatch) -> None:
    _platform(monkeypatch, xpu=True)
    _switch(monkeypatch, on=True)
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    cfg = _config("Qwen4MoeForConditionalGeneration")
    assert VllmConfig._maybe_enable_breakable_cudagraph(cfg) is True
    assert cfg.compilation_config.mode == CompilationMode.NONE


@pytest.mark.parametrize(
    ("arch", "xpu"),
    [
        # Other lanes keep their default under the switch.
        ("Qwen3_5MoeForConditionalGeneration", True),
        ("DeepseekV4ForCausalLM", True),
        # The switch is XPU-only.
        ("Qwen4MoeForConditionalGeneration", False),
    ],
)
def test_switch_is_scoped_to_qwen4_on_xpu(monkeypatch, arch, xpu) -> None:
    _platform(monkeypatch, xpu=xpu)
    _switch(monkeypatch, on=True)
    assert VllmConfig._uses_breakable_cudagraph_by_default(_config(arch)) is True


@pytest.mark.parametrize(
    ("arch", "xpu", "on", "expected"),
    [
        ("Qwen4MoeForConditionalGeneration", True, True, True),
        ("Qwen4ExpForConditionalGeneration", True, True, True),
        ("Qwen4MoeForConditionalGeneration", True, False, False),
        ("Qwen4MoeForConditionalGeneration", False, True, False),
        ("Qwen3_5MoeForConditionalGeneration", True, True, False),
    ],
)
def test_one_predicate_drives_the_switch(monkeypatch, arch, xpu, on, expected):
    """The same predicate also picks custom_ops 'all' (the XPU kernels) over
    the Inductor default 'none' (forward_native) when custom_ops is unset."""
    _platform(monkeypatch, xpu=xpu)
    _switch(monkeypatch, on=on)
    model_config = SimpleNamespace(architectures=[arch], hf_text_config=None)
    assert qwen4_xpu_compile(model_config) is expected
    assert qwen4_xpu_compile(None) is False


def _splitting_ops(monkeypatch: pytest.MonkeyPatch, on: bool) -> list[str]:
    _switch(monkeypatch, on=on)
    cc = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    cc.set_splitting_ops_for_v1(all2all_backend="naive")
    assert cc.splitting_ops is not None
    return list(cc.splitting_ops)


def test_splitting_ops_add_the_qsa_op_only_under_the_switch(monkeypatch) -> None:
    unset = _splitting_ops(monkeypatch, on=False)
    with_switch = _splitting_ops(monkeypatch, on=True)
    assert QSA_OP not in unset
    assert QSA_OP in with_switch
    # Unset is the previous list, unchanged.
    assert [op for op in with_switch if op != QSA_OP] == unset
    # The PLE conv and the XPU GDN core already split.
    assert "vllm::qwen4_exp_ple_short_conv" in unset
    assert "vllm::gdn_attention_core_xpu" in unset


# ---------------------------------------------------------------------------
# Tracing: the QSA owner, the PLE and a decoder layer
# ---------------------------------------------------------------------------


class _Proj(nn.Module):
    """A linear returning ``(out, None)`` like vLLM's parallel linears."""

    def __init__(self, n_in: int, n_out: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            torch.randn(n_out, n_in, generator=g) * n_in**-0.5, requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x, self.weight), None


def _project_qkv_gate(qkv: torch.Tensor, positions: torch.Tensor):
    q, gate, k, v = qkv.split([Q_SIZE, Q_SIZE, KV_SIZE, KV_SIZE], dim=-1)
    return q, k, v, gate


def _fake_run_qsa(projected_qk, positions, query, key, value, output, gate, qkv):
    """Stands in for the kernels: reads every input, writes the output in place."""
    n = output.shape[0]
    mixed = query[:n] * torch.sigmoid(gate[:n].view(n, NH, HD))
    mixed = mixed + key[:n].mean(dim=1, keepdim=True) - value[:n].mean(1, True)
    output.copy_(mixed + projected_qk[:n, :1].unsqueeze(-1))


def _qsa_owner(opaque: bool, fake_run: bool = True) -> Qwen4ExpQSAAttention:
    owner = object.__new__(Qwen4ExpQSAAttention)
    nn.Module.__init__(owner)
    owner.num_heads, owner.num_kv_heads, owner.head_dim = NH, NKV, HD
    owner.q_size, owner.kv_size, owner.index_qk_size = Q_SIZE, KV_SIZE, IQK
    owner.fuse_indexer_projection = True
    owner.use_fused_qsa_prepare = False
    owner.qkv_proj = _Proj(N_EMBD, 2 * Q_SIZE + 2 * KV_SIZE + IQK, 11)
    owner.o_proj = _Proj(Q_SIZE, N_EMBD, 12)
    owner._project_qkv_gate = _project_qkv_gate
    owner.layer_name = QSA_NAME
    owner.qsa_opaque_op = opaque
    if fake_run:
        owner._run_qsa = _fake_run_qsa
    return owner


def _targets(gm: fx.GraphModule) -> list[str]:
    return [
        str(node.target)
        for node in gm.graph.nodes
        if node.op in ("call_function", "call_method")
    ]


def _count(gm: fx.GraphModule, name: str) -> int:
    return sum(name in target for target in _targets(gm))


def _trace(fn, *args) -> tuple[fx.GraphModule, object]:
    graphs: list[fx.GraphModule] = []

    def backend(gm: fx.GraphModule, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
    out = compiled(*args)
    assert len(graphs) == 1
    return graphs[0], out


def test_base_qsa_trace_bakes_the_profile_branch(monkeypatch) -> None:
    """The defect the op removes: traced into, the body is the profile branch."""
    owner = _qsa_owner(opaque=False, fake_run=False)
    monkeypatch.setattr(
        qsa_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )
    monkeypatch.setattr(qsa_module, "reserve_qsa_prefill_scratch", lambda device: None)
    monkeypatch.setattr(qsa_module, "get_current_vllm_config_or_none", lambda: None)
    hidden = torch.randn(TOKENS, N_EMBD)
    positions = torch.arange(TOKENS)
    try:
        gm, _ = _trace(lambda p, h: owner(p, h), positions, hidden)
    except Exception as exc:  # Dynamo refused the body: also a defect.
        print(f"base trace refused: {type(exc).__name__}")
        return
    assert _count(gm, "qwen4_exp_xpu_qsa_run") == 0
    assert _count(gm, "zero_") == 1, _targets(gm)
    print("base trace: the QSA body became output.zero_()")


def test_qsa_owner_traces_around_the_op(monkeypatch) -> None:
    owner = _qsa_owner(opaque=True)
    monkeypatch.setattr(
        qsa_run,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={QSA_NAME: owner}),
    )
    torch.manual_seed(3)
    hidden = torch.randn(TOKENS, N_EMBD)
    positions = torch.arange(TOKENS)
    gm, out = _trace(lambda p, h: owner(p, h), positions, hidden)
    assert _count(gm, "qwen4_exp_xpu_qsa_run") == 1, _targets(gm)
    assert _count(gm, "zero_") == 0

    # The same layer eagerly, and through the direct call it replaces.
    eager = owner(positions, hidden)
    owner.qsa_opaque_op = False
    direct = owner(positions, hidden)
    assert torch.equal(out, eager)
    assert torch.equal(eager, direct)

    # The piecewise backend splits there: the op is a piece of its own.
    _, items = split_graph(gm, [QSA_OP])
    splitting = [item for item in items if item.is_splitting_graph]
    assert len(splitting) == 1
    assert _count(splitting[0].graph, "qwen4_exp_xpu_qsa_run") == 1


def test_qsa_owner_runs_under_aot_autograd(monkeypatch) -> None:
    """Functionalized (the mutated output declared), the result is unchanged."""
    owner = _qsa_owner(opaque=True)
    monkeypatch.setattr(
        qsa_run,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={QSA_NAME: owner}),
    )
    torch.manual_seed(4)
    positions = torch.arange(TOKENS)
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda p, h: owner(p, h), backend="aot_eager", fullgraph=True, dynamic=True
    )
    for tokens in (TOKENS, 9, 2):
        hidden = torch.randn(tokens, N_EMBD)
        positions = torch.arange(tokens)
        torch.testing.assert_close(
            compiled(positions, hidden), owner(positions, hidden), rtol=0, atol=0
        )


def _ple() -> Qwen4ExpPLE:
    ple = object.__new__(Qwen4ExpPLE)
    nn.Module.__init__(ple)
    ple.hc, ple.n_embd = HC, N_EMBD
    ple.hc_dim = HC * N_EMBD
    ple.n_heads, ple.head_dim = 2, 8
    ple.prefix = PLE_NAME
    ple.eps = EPS
    ple.kv_proj = nn.Linear(16, ple.hc_dim + N_EMBD, bias=False)
    ple.norm_key = nn.Module()
    ple.norm_key.weight = nn.Parameter(torch.zeros(ple.hc_dim), requires_grad=False)
    ple.norm_query = nn.Module()
    ple.norm_query.weight = nn.Parameter(torch.zeros(ple.hc_dim), requires_grad=False)
    ple.norm_conv = nn.Module()
    ple.norm_conv.weight = nn.Parameter(torch.zeros(N_EMBD), requires_grad=False)
    return ple


def _hc() -> HyperConnection:
    config = SimpleNamespace(
        hc_count=HC, hidden_size=N_EMBD, hc_lowrank=LOWRANK, rms_norm_eps=EPS
    )
    return HyperConnection(config, has_inject=True, prefix="hc").float()


class _Layer(nn.Module):
    """``Qwen4ExpDecoderLayer.forward`` with the real HC, QSA owner and PLE."""

    def __init__(self, layer_type: str, ple: bool) -> None:
        super().__init__()
        self.hc = HC
        self.layer_type = layer_type
        self.attn_hyper_connection = _hc()
        self.mlp_hyper_connection = _hc()
        self.ple = _ple() if ple else None
        if layer_type == "linear_attention":
            self.linear_attn = lambda hidden_states: hidden_states * 0.5
        else:
            self.self_attn = _qsa_owner(opaque=True)
        self.mlp = lambda hidden_states: hidden_states * 0.25

    forward = Qwen4ExpDecoderLayer.forward


def test_decoder_layers_trace_with_the_splitting_ops(monkeypatch) -> None:
    """A GDN layer carrying PLE, then a QSA layer: one graph, split at the ops."""
    _switch(monkeypatch, on=True)
    layers = [_Layer("linear_attention", ple=True), _Layer("indexed_attention", False)]

    def run(embedding: torch.Tensor, positions: torch.Tensor):
        residual = block_output = injection = None
        for layer in layers:
            residual, block_output, injection = layer(
                hidden_states=embedding,
                residual=residual,
                positions=positions,
                block_output=block_output,
                injection=injection,
            )
        return residual, block_output, injection

    splitting_ops = _splitting_ops(monkeypatch, on=True)
    seen: dict[str, object] = {}

    class _Captured(Exception):
        pass

    def backend(gm: fx.GraphModule, example_inputs):
        # Read the graph here: Dynamo drops it once the backend raises. The
        # backend raises because the HC and PLE ops only ran their fake
        # kernels while Dynamo traced; executing them needs the XPU kernels.
        seen["targets"] = _targets(gm)
        _, items = split_graph(gm, splitting_ops)
        seen["pieces"] = [
            (
                item.is_splitting_graph,
                [t for t in _targets(item.graph) if "qwen4_exp" in t],
            )
            for item in items
        ]
        raise _Captured

    torch._dynamo.reset()
    embedding = torch.randn(TOKENS, N_EMBD)
    positions = torch.arange(TOKENS)
    compiled = torch.compile(run, backend=backend, fullgraph=True, dynamic=True)
    with pytest.raises(Exception) as caught:
        compiled(embedding, positions)
    assert "pieces" in seen, caught.value
    targets = seen["targets"]
    assert isinstance(targets, list)
    assert sum("qwen4_exp_xpu_qsa_run" in t for t in targets) == 1, targets
    assert sum("qwen4_exp_ple_short_conv" in t for t in targets) == 1, targets
    assert sum("qwen4_exp_xpu_ple_lookup" in t for t in targets) == 1, targets
    assert sum("qwen4_exp_xpu_hc_" in t for t in targets) == 4, targets
    assert not any("zero_" in t for t in targets)

    pieces = seen["pieces"]
    print("pieces:", pieces)
    # GDN layer: PLE lookup and gate, then the conv splits; the HC ops of both
    # layers up to the QSA op compile together; the QSA op splits; the last HC
    # compiles.
    assert pieces == [
        (False, ["vllm.qwen4_exp_xpu_ple_lookup", "vllm.qwen4_exp_xpu_ple_gate"]),
        (True, ["vllm.qwen4_exp_ple_short_conv"]),
        (
            False,
            [
                "vllm.qwen4_exp_xpu_hc_mix",
                "vllm.qwen4_exp_xpu_hc_combine_and_mix",
                "vllm.qwen4_exp_xpu_hc_combine_and_mix",
            ],
        ),
        (True, ["vllm.qwen4_exp_xpu_qsa_run"]),
        (False, ["vllm.qwen4_exp_xpu_hc_combine_and_mix"]),
    ]
