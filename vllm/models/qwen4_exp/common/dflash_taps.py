# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which Qwen4Exp feature a DFlash2 drafter reads at each of its target layers.

Two conventions exist for the tap ``k`` of ``dflash_config.target_layer_ids``:

* ``stream_mean``: layer ``k`` after it completes, averaged over the hyper-connection
  streams. The QFN drafter is trained on it; it is the default.
* ``post_next_hc_mix``: the attention input of layer ``k + 1``, the learned
  hyper-connection mix of the streams after layer ``k`` completes (and after that
  layer's PLE, where it has one). The RadixArk Qwen4 drafter is trained on SGLang
  captures of it.

A drafter names its source with ``dflash_config.feature_source``. Without it, a
drafter converted from SpecForge to the SGLang layout
(``specforge_artifact.format == "sglang"``) reads the next mix, and every other
drafter reads the stream mean.
"""

from typing import Any

STREAM_MEAN = "stream_mean"
POST_NEXT_HC_MIX = "post_next_hc_mix"
FEATURE_SOURCES = (STREAM_MEAN, POST_NEXT_HC_MIX)


def dflash_feature_source(draft_hf_config: Any) -> str:
    """The feature source of the drafter config; raises on an unknown name."""
    dflash_config = getattr(draft_hf_config, "dflash_config", None) or {}
    source = dflash_config.get("feature_source")
    if source is not None:
        if source not in FEATURE_SOURCES:
            raise ValueError(
                f"Unknown dflash_config.feature_source {source!r}; "
                f"expected one of {FEATURE_SOURCES}"
            )
        return source
    artifact = getattr(draft_hf_config, "specforge_artifact", None) or {}
    if artifact.get("format") == "sglang":
        return POST_NEXT_HC_MIX
    return STREAM_MEAN


def dflash_taps_next_attention_input(draft_hf_config: Any) -> bool:
    return dflash_feature_source(draft_hf_config) == POST_NEXT_HC_MIX
