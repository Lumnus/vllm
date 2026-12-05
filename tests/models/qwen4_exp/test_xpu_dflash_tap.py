# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of which feature a DFlash2 drafter reads from the Qwen4Exp target.

A drafter trained on SGLang captures (``specforge_artifact.format == "sglang"``)
reads, at tap ``k``, the attention input of layer ``k + 1``: the learned
hyper-connection mix after PLE. The QFN drafter reads the stream mean of layer ``k``
completed, and has to keep reading it bit for bit. The layers run the real
``Qwen4ExpDecoderLayer.forward`` over torch hyper-connection ops and stub blocks.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.models.qwen4_exp.test_xpu_hc import (  # noqa: F401
    N_EMBD,
    TOKENS,
    _hc_with_weights,
    _Layer,
    _no_tp,
    _pp_group,
    _torch_ops,
    _unfused_layer,
)
from vllm.model_executor.models import config as config_module
from vllm.models.qwen4_exp.common.dflash_taps import (
    POST_NEXT_HC_MIX,
    STREAM_MEAN,
    dflash_feature_source,
    dflash_taps_next_attention_input,
)
from vllm.models.qwen4_exp.xpu import model as model_module
from vllm.models.qwen4_exp.xpu.model import Qwen4ExpModel
from vllm.platforms import current_platform

LAYERS = 6

# The keys of the drafters' configs that decide the feature source.
RADIXARK = SimpleNamespace(
    architectures=["DFlash2DraftModel"],
    dflash_config={"block_size": 8, "target_layer_ids": [1, 3]},
    specforge_artifact={"format": "sglang", "version": 1},
    is_causal=True,
)
QFN = SimpleNamespace(
    architectures=["DFlash2DraftModel"],
    dflash_config={"block_size": 8, "target_layer_ids": [1, 3]},
    is_causal=False,
)


class _Probe(_Layer):
    """A layer that records what its attention block receives."""

    def __init__(self, seed: int, ple: bool = False):
        super().__init__(seed, ple=ple)
        self.seen: list[torch.Tensor] = []

        def attend(hidden_states: torch.Tensor) -> torch.Tensor:
            self.seen.append(hidden_states.clone())
            return hidden_states * 0.5

        self.linear_attn = attend


def _layers(ple_at: tuple[int, ...] = ()) -> list[_Probe]:
    return [_Probe(2 * i, ple=i in ple_at) for i in range(LAYERS)]


def _model(layers, aux_layers, draft=None, **overrides) -> Any:
    values: dict[str, Any] = dict(
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        hyper_connection_mixer=_hc_with_weights(99, has_inject=False),
        _mtp_hidden_buffer=None,
        aux_hidden_state_layers=aux_layers,
    )
    if draft is not None:
        values["aux_next_mix"] = dflash_taps_next_attention_input(draft)
    return SimpleNamespace(**(values | overrides))


def _forward(model, monkeypatch):
    monkeypatch.setattr(model_module, "get_pp_group", lambda: _pp_group(True))
    torch.manual_seed(5)
    return Qwen4ExpModel.forward(
        model,
        input_ids=torch.zeros(TOKENS, dtype=torch.int64),
        positions=torch.arange(TOKENS),
        inputs_embeds=torch.randn(TOKENS, N_EMBD),
    )


def _embedding() -> torch.Tensor:
    torch.manual_seed(5)
    return torch.randn(TOKENS, N_EMBD)


def _state_after(layers, count: int) -> torch.Tensor:
    """The completed wide state after the first ``count`` layers, stepped by hand."""
    state = _embedding().unsqueeze(1).expand(-1, layers[0].hc, -1).contiguous()
    for layer in layers[:count]:
        state = _unfused_layer(layer, state)
    return state


@pytest.mark.parametrize("ple_at", [(), (2,), (1,), (1, 2)])
def test_sglang_drafter_taps_the_attention_input_of_the_next_layer(
    monkeypatch, ple_at
) -> None:
    """Tap 2 is the attention input of layer index 2, after its PLE if it has one;
    the stream mean of layer index 1 completed (what the base captured) differs."""
    _torch_ops(monkeypatch)
    layers = _layers(ple_at)
    (hidden, aux) = _forward(_model(layers, (2, 4), RADIXARK), monkeypatch)
    assert len(aux) == 2

    for tap, captured in zip((2, 4), aux, strict=True):
        assert captured.shape == (TOKENS, N_EMBD)
        # Independent of the model loop: the state after layer tap - 1, then PLE
        # of layer tap if it has one, then layer tap's own mix.
        state = _state_after(layers, tap)
        following = layers[tap]
        if following.ple is not None:
            state = following.ple(state)
        expected = following.attn_hyper_connection.mix(state)[0]
        torch.testing.assert_close(captured, expected)
        # And it is the tensor the attention block of that layer received.
        assert torch.equal(captured, following.seen[0])
        # Not the stream mean of the completed state.
        assert not torch.allclose(captured, _state_after(layers, tap).mean(dim=1))

    # The target's own results do not depend on the drafter.
    for layer in layers:
        layer.seen.clear()
    plain = _forward(_model(layers, ()), monkeypatch)
    assert torch.equal(hidden, plain)


def test_the_tap_after_a_ple_layer_is_taken_after_its_ple(monkeypatch) -> None:
    """The mix at a PLE layer sees the PLE-added state, unlike the combined one."""
    _torch_ops(monkeypatch)
    layers = _layers(ple_at=(2,))
    (_, aux) = _forward(_model(layers, (2,), RADIXARK), monkeypatch)
    state = _state_after(layers, 2)
    without_ple = layers[2].attn_hyper_connection.mix(state)[0]
    assert not torch.allclose(aux[0], without_ple)


@pytest.mark.parametrize("aux_layers", [(2,), (2, 4), (1, 3, 5)])
@pytest.mark.parametrize("ple_at", [(), (2,)])
def test_qfn_drafter_keeps_the_stream_mean_bit_for_bit(
    monkeypatch, aux_layers, ple_at
) -> None:
    """The QFN config (no ``specforge_artifact``) gets what the base loop captured:
    each tapped layer's completed state, averaged over the streams."""
    _torch_ops(monkeypatch)
    assert not dflash_taps_next_attention_input(QFN)
    layers = _layers(ple_at)
    (hidden, aux) = _forward(_model(layers, aux_layers, QFN), monkeypatch)

    # The base capture, written out: the next layer hands back the combined state.
    residual = block = injection = None
    expected = []
    reuse = False
    embedding = _embedding()
    for index, layer in enumerate(layers):
        if reuse:
            residual, block, injection, completed = layer(
                positions=None,
                hidden_states=embedding,
                residual=residual,
                block_output=block,
                injection=injection,
                return_combined=True,
            )
            expected.append(completed.mean(dim=1))
        else:
            residual, block, injection = layer(
                positions=None,
                hidden_states=embedding,
                residual=residual,
                block_output=block,
                injection=injection,
            )
        reuse = index + 1 in aux_layers and index + 1 < len(layers)
    assert len(aux) == len(expected) == len(aux_layers)
    for actual, reference in zip(aux, expected, strict=True):
        assert torch.equal(actual, reference)

    # Same run with the flag absent altogether (the base model): identical.
    base_layers = _layers(ple_at)
    (base_hidden, base_aux) = _forward(_model(base_layers, aux_layers), monkeypatch)
    assert torch.equal(hidden, base_hidden)
    for actual, reference in zip(aux, base_aux, strict=True):
        assert torch.equal(actual, reference)


def test_a_next_mix_tap_on_the_last_layer_of_the_rank_is_refused(monkeypatch) -> None:
    _torch_ops(monkeypatch)
    with pytest.raises(NotImplementedError, match="next layer"):
        _forward(_model(_layers(), (LAYERS,), RADIXARK), monkeypatch)
    # The stream mean still has a path there.
    _forward(_model(_layers(), (LAYERS,), QFN), monkeypatch)


def test_layer_returns_the_attention_input_only_when_asked(monkeypatch) -> None:
    _torch_ops(monkeypatch)
    layer = _Probe(0)
    embedding = _embedding()
    first = layer(hidden_states=embedding, residual=None)
    assert len(first) == 3
    second = _Probe(2)
    out = second(
        hidden_states=embedding,
        residual=first[0],
        block_output=first[1],
        injection=first[2],
        return_combined=True,
    )
    assert len(out) == 4
    both = _Probe(2)
    out5 = both(
        hidden_states=embedding,
        residual=first[0],
        block_output=first[1],
        injection=first[2],
        return_combined=True,
        return_attn_input=True,
    )
    assert len(out5) == 5
    assert torch.equal(out5[4], both.seen[0])
    for a, b in zip(out, out5[:4], strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    ("draft", "source"),
    [
        (RADIXARK, POST_NEXT_HC_MIX),
        (QFN, STREAM_MEAN),
        (SimpleNamespace(dflash_config=None), STREAM_MEAN),
        (
            SimpleNamespace(
                dflash_config={"feature_source": "post_next_hc_mix"},
            ),
            POST_NEXT_HC_MIX,
        ),
        (
            SimpleNamespace(
                dflash_config={"feature_source": "stream_mean"},
                specforge_artifact={"format": "sglang"},
            ),
            STREAM_MEAN,
        ),
        (
            SimpleNamespace(
                dflash_config={}, specforge_artifact={"format": "specforge"}
            ),
            STREAM_MEAN,
        ),
    ],
)
def test_feature_source_follows_the_drafter_config(draft, source) -> None:
    assert dflash_feature_source(draft) == source


def test_unknown_feature_source_is_refused() -> None:
    draft = SimpleNamespace(dflash_config={"feature_source": "pre_hc"})
    with pytest.raises(ValueError, match="feature_source"):
        dflash_feature_source(draft)


TEXT = SimpleNamespace(
    hidden_size=2048, vocab_size=248320, hc_count=4, num_hidden_layers=40
)


def _spec(draft_ids, **draft_values) -> Any:
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        dflash_config={"target_layer_ids": draft_ids, "block_size": 8},
        hidden_size=2048,
        vocab_size=248320,
        **draft_values,
    )
    return SimpleNamespace(
        num_speculative_tokens=7, draft_model_config=SimpleNamespace(hf_config=draft)
    )


@pytest.fixture
def on_xpu(monkeypatch) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)


def test_contract_accepts_the_radixark_taps(on_xpu) -> None:
    config_module._verify_qwen4_exp_dflash2(
        _spec([19, 23, 27, 31, 35], specforge_artifact={"format": "sglang"}), TEXT
    )


def test_contract_needs_a_next_layer_for_a_next_mix_tap(on_xpu) -> None:
    sglang = {"specforge_artifact": {"format": "sglang"}}
    config_module._verify_qwen4_exp_dflash2(_spec([38], **sglang), TEXT)
    for last in (39, 40):
        with pytest.raises(NotImplementedError, match="DFlash2"):
            config_module._verify_qwen4_exp_dflash2(_spec([last], **sglang), TEXT)
    # The stream mean keeps its range.
    config_module._verify_qwen4_exp_dflash2(_spec([39]), TEXT)
    config_module._verify_qwen4_exp_dflash2(_spec([40]), TEXT)
