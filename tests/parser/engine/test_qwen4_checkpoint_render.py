# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drive the `qwen4` reasoning and tool parsers over text rendered by the
checkpoint's own tokenizer and chat template.

Set QWEN4_CHECKPOINT_DIR to a Qwen4-35B-A3B checkpoint directory (the one with
`tokenization_qwen4.py` and `tokenizer-compat/`); the module skips otherwise.
Both the reference tokenizer (`trust_remote_code`, tiktoken) and the compat
tokenizer (Jinja template + `response_template`) are exercised.
"""

import json
import os
import re

import pytest

CKPT = os.environ.get("QWEN4_CHECKPOINT_DIR")
pytestmark = pytest.mark.skipif(
    not CKPT or not os.path.isdir(os.path.join(CKPT or "", "tokenizer-compat")),
    reason="QWEN4_CHECKPOINT_DIR not set to a Qwen4 checkpoint directory",
)

from vllm.entrypoints.openai.chat_completion.protocol import (  # noqa: E402
    ChatCompletionRequest,
)
from vllm.parser.parser_manager import ParserManager  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
            },
        },
    }
]
MESSAGES = [{"role": "user", "content": "Weather in Paris for 3 days?"}]
SPECIALS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"]
TOOL_TEXT = (
    "<tool_call>\n<function=get_forecast>\n<parameter=city>\nParis\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
)


@pytest.fixture(scope="module", params=["reference", "compat"])
def tok(request):
    from transformers import AutoTokenizer

    if request.param == "reference":
        return AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
    return AutoTokenizer.from_pretrained(os.path.join(CKPT, "tokenizer-compat"))


def _ids(tok, text: str) -> list[int]:
    """Token ids with the protocol tokens as their control ids."""
    out: list[int] = []
    for part in re.split("(" + "|".join(map(re.escape, SPECIALS)) + ")", text):
        if not part:
            continue
        if part in SPECIALS:
            out.append(tok.convert_tokens_to_ids(part))
        else:
            out.extend(tok.encode(part, add_special_tokens=False))
    return out


def _render(tok, effort: str, tools=None) -> str:
    return tok.apply_chat_template(
        MESSAGES,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
    )


def _parser(tok, effort: str, tool_choice="auto", tools=None):
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4",
        reasoning_parser_name="qwen4",
        enable_auto_tools=True,
        tokenizer=tok,
    )
    assert parser_cls is not None
    parser = parser_cls(tok, chat_template_kwargs={"reasoning_effort": effort})
    kwargs = dict(model="m", messages=MESSAGES)
    if tools:
        kwargs.update(tools=tools, tool_choice=tool_choice)
    request = parser.adjust_request(ChatCompletionRequest(**kwargs))
    return parser, request


def _stream(tok, effort, text, tools=None, tool_choice="auto"):
    parser, request = _parser(tok, effort, tool_choice, tools)
    prompt_ids = _ids(tok, _render(tok, effort, tools))
    ids = _ids(tok, text)
    reasoning = content = ""
    calls: dict[int, dict] = {}
    for i, token_id in enumerate(ids):
        delta = parser.parse_delta(
            tok.decode([token_id]),
            [token_id],
            request,
            prompt_token_ids=prompt_ids,
            finished=i == len(ids) - 1,
        )
        if delta is None:
            continue
        reasoning += getattr(delta, "reasoning", None) or ""
        content += delta.content or ""
        for tc in delta.tool_calls or []:
            slot = calls.setdefault(tc.index, {"name": "", "arguments": ""})
            if tc.function:
                slot["name"] += tc.function.name or ""
                slot["arguments"] += tc.function.arguments or ""
    return reasoning, content, calls


def test_prompt_shape(tok):
    off = _render(tok, "off")
    high = _render(tok, "high")
    assert off.endswith("<|im_start|>assistant\n<think></think>")
    assert "Reasoning effort is set to off." in off
    assert high.endswith("<|im_start|>assistant\n<think>")
    assert "Reasoning effort is set to high." in high


def test_reasoning_off_is_content(tok):
    parser, request = _parser(tok, "off")
    text = "Paris is sunny.\nTomorrow: rain."
    reasoning, content, calls = parser.parse(
        text, request, enable_auto_tools=True, model_output_token_ids=_ids(tok, text)
    )
    assert (reasoning, content, calls) == (None, text, [])
    r, c, streamed = _stream(tok, "off", text + "<|im_end|>")
    assert (r, c.strip(), streamed) == ("", text, {})


def test_reasoning_on_splits_at_think_end(tok):
    parser, request = _parser(tok, "high")
    text = "The user wants a greeting.\n</think>\n\nHello there."
    reasoning, content, calls = parser.parse(
        text, request, enable_auto_tools=True, model_output_token_ids=_ids(tok, text)
    )
    assert reasoning.strip() == "The user wants a greeting."
    assert content.strip() == "Hello there."
    assert not calls
    r, c, streamed = _stream(tok, "high", text + "<|im_end|>")
    assert r.strip() == "The user wants a greeting."
    assert c.strip() == "Hello there."
    assert streamed == {}


@pytest.mark.parametrize("effort", ["off", "high"])
@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_tool_call_xml(tok, effort, tool_choice):
    head = "" if effort == "off" else "Need the forecast tool.\n</think>\n\n"
    text = head + TOOL_TEXT
    parser, request = _parser(tok, effort, tool_choice, TOOLS)
    reasoning, content, calls = parser.parse(
        text, request, enable_auto_tools=True, model_output_token_ids=_ids(tok, text)
    )
    assert [c.name for c in calls] == ["get_forecast"]
    assert json.loads(calls[0].arguments) == {"city": "Paris", "days": 3}
    assert not (content or "").strip()
    assert (reasoning is None) == (effort == "off")
    r, c, streamed = _stream(tok, effort, text + "<|im_end|>", TOOLS, tool_choice)
    assert streamed[0]["name"] == "get_forecast"
    assert json.loads(streamed[0]["arguments"]) == {"city": "Paris", "days": 3}
    assert not c.strip()


def test_required_choice_constrains_to_the_xml_call(tok):
    """`tool_choice: required` becomes a structural tag over the checkpoint's
    own `<tool_call>` XML, and a real call is accepted by its grammar."""
    xgr = pytest.importorskip("xgrammar")
    parser, request = _parser(tok, "off", "required", TOOLS)
    assert request.tool_choice == "required"
    tag = request.structured_outputs.structural_tag
    assert "<tool_call>\\n<function=get_forecast>" in tag
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=len(tok))
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_structural_tag(tag))
    assert all(matcher.accept_token(t) for t in _ids(tok, TOOL_TEXT))
