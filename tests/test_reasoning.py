"""Tests for showing model reasoning and explaining when there is none.

Reasoning reaches termcoder in several shapes depending on the provider: a
dedicated field (under more than one name), provider-specific fields, or inline
tags in the content. These tests cover each shape, the non-streaming path, the
rule for replaying reasoning within a turn, and the capability lookup that lets
the UI say "this model does not reason" instead of showing nothing.
"""

from __future__ import annotations

import io
import sys
from types import ModuleType, SimpleNamespace

import pytest
from rich.console import Console

from termcoder.config import ModelConfig, default_models
from termcoder.llm.messages import (
    assistant_message_to_dict,
    without_stale_reasoning,
)
from termcoder.llm.thinking import ThinkingFilter, split_thinking, strip_thinking
from termcoder.providers.capabilities import ModelCapabilities, parse_show_response
from termcoder.providers.llm_client import LLMClient, _reasoning_text
from termcoder.providers.usage import UsageTracker
from termcoder.ui.renderer import Renderer
from termcoder.ui.repl import Repl


# Field shapes


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning", "thinking"])
def test_reasoning_is_read_from_each_known_field(field):
    delta = SimpleNamespace(content=None, **{field: "pondering"})
    assert _reasoning_text(delta) == "pondering"


def test_reasoning_is_read_from_provider_specific_fields():
    delta = SimpleNamespace(content=None, provider_specific_fields={"reasoning": "hmm"})
    assert _reasoning_text(delta) == "hmm"
    assert _reasoning_text(SimpleNamespace(content="x", provider_specific_fields=None)) is None


def test_only_one_field_is_used_when_two_carry_the_same_text():
    delta = SimpleNamespace(reasoning_content="same", reasoning="same")
    assert _reasoning_text(delta) == "same"


def test_non_text_reasoning_values_are_ignored():
    assert _reasoning_text(SimpleNamespace(reasoning={"effort": "high"})) is None
    assert _reasoning_text(SimpleNamespace(reasoning_content="")) is None


def _fake_litellm(monkeypatch, chunks=(), message=None):
    fake = ModuleType("litellm")

    def completion(messages=None, stream=False, **kwargs):
        if stream:
            return iter(chunks)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    def stream_chunk_builder(collected, messages=None):
        final = SimpleNamespace(content="answer", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=final)], usage=None)

    fake.completion = completion
    fake.stream_chunk_builder = stream_chunk_builder
    monkeypatch.setitem(sys.modules, "litellm", fake)


def _chunk(content=None, **fields):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, **fields))])


def _model(name="ollama_chat/qwen3"):
    return ModelConfig(name="test", model=name, cache_prompts=False)


def test_streaming_routes_the_openai_style_reasoning_field(monkeypatch):
    _fake_litellm(monkeypatch, chunks=[_chunk(reasoning="step one. "), _chunk(content="answer")])
    seen: list[str] = []
    text: list[str] = []
    LLMClient(_model()).complete([], on_text=text.append, on_thinking=seen.append)
    assert seen == ["step one. "]
    assert text == ["answer"]


def test_non_streaming_still_reports_reasoning(monkeypatch):
    message = SimpleNamespace(content="answer", tool_calls=None, reasoning_content="thought")
    _fake_litellm(monkeypatch, message=message)
    seen: list[str] = []
    LLMClient(_model(), stream=False).complete([], on_thinking=seen.append)
    assert seen == ["thought"]


def test_non_streaming_reports_inline_reasoning_and_strips_it(monkeypatch):
    message = SimpleNamespace(content="<think>inline</think>answer", tool_calls=None)
    _fake_litellm(monkeypatch, message=message)
    seen: list[str] = []
    result = LLMClient(_model(), stream=False).complete([], on_thinking=seen.append)
    assert seen == ["inline"]
    assert result.message.content == "answer"


# Inline tags


def _feed(chunks):
    thinking_filter = ThinkingFilter()
    visible, thinking = "", ""
    for chunk in chunks:
        v, t = thinking_filter.feed(chunk)
        visible, thinking = visible + v, thinking + t
    v, t = thinking_filter.flush()
    return visible + v, thinking + t


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("<think>", "</think>"),
        ("<thinking>", "</thinking>"),
        ("<reasoning>", "</reasoning>"),
        ("[THINK]", "[/THINK]"),
    ],
)
def test_leading_reasoning_tags_of_every_style_are_separated(opening, closing):
    text = f"\n{opening}plan the work{closing}The answer."
    assert _feed([text]) == ("\nThe answer.", "plan the work")
    # Also when the tags are split across chunk boundaries.
    pieces = [text[i : i + 3] for i in range(0, len(text), 3)]
    assert _feed(pieces) == ("\nThe answer.", "plan the work")


def test_less_common_tags_are_literal_text_after_the_answer_started():
    text = "Wrap it in <thinking>...</thinking> or [THINK]...[/THINK] tags."
    assert _feed([text]) == (text, "")
    assert strip_thinking(text) == text


def test_think_tag_is_still_recognized_mid_answer():
    assert _feed(["before <think>hidden</think> after"]) == ("before  after", "hidden")


def test_a_bracket_that_is_not_a_tag_is_released():
    assert _feed(["[", "1, 2] is a list"]) == ("[1, 2] is a list", "")
    assert _feed(["<", "div>"]) == ("<div>", "")


def test_split_thinking_returns_both_parts():
    assert split_thinking("[THINK]why[/THINK]because") == ("because", "why")


# Replaying reasoning within a turn


def test_reasoning_is_kept_on_the_message_only_when_asked():
    message = SimpleNamespace(
        content="",
        tool_calls=None,
        reasoning_content="thought",
        thinking_blocks=[{"type": "thinking", "thinking": "thought", "signature": "s"}],
    )
    assert set(assistant_message_to_dict(message)) == {"role", "content"}
    kept = assistant_message_to_dict(message, reasoning_fields=("thinking_blocks",))
    assert kept["thinking_blocks"][0]["signature"] == "s"
    assert "reasoning_content" not in kept


def test_reasoning_is_dropped_from_finished_turns_only():
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "a", "reasoning_content": "old"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "", "tool_calls": [], "reasoning_content": "live"},
        {"role": "tool", "tool_call_id": "x", "content": "r"},
    ]
    cleaned = without_stale_reasoning(messages)
    assert "reasoning_content" not in cleaned[1]
    assert cleaned[3]["reasoning_content"] == "live"
    assert "reasoning_content" in messages[1]  # the input is not modified
    untouched = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    assert without_stale_reasoning(untouched) is untouched


def test_only_providers_that_need_it_get_reasoning_replayed():
    def fields(model):
        return ModelConfig(name="m", model=model).replayed_reasoning_fields()

    assert fields("ollama_chat/qwen3") == ()
    assert fields("gpt-6.2-sol") == ()
    assert fields("gemini/gemini-4-carbon") == ()
    assert fields("claude-sonnet-5-5") == ("thinking_blocks",)
    assert fields("bedrock/anthropic.claude-opus-5-5") == ("thinking_blocks",)
    assert fields("deepseek/deepseek-reasoner") == ("reasoning_content",)
    assert LLMClient(_model("claude-sonnet-5-5")).replayed_reasoning_fields == ("thinking_blocks",)


# Sampling parameters and Ollama context size


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-7",
        "claude-sonnet-5-5",
        "anthropic/claude-haiku-5-5",
        "gpt-5.5",
        "gpt-6.2-sol",
        "openai/o4-mini",
        "o3",
        "gemini/gemini-4-carbon",
    ],
)
def test_temperature_is_omitted_for_families_that_reject_it(model):
    kwargs = ModelConfig(name="m", model=model).to_completion_kwargs()
    assert "temperature" not in kwargs, model


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-5",
        "claude-sonnet-4-20250514",
        "claude-3-5-sonnet-20241022",
        "gpt-4o",
        "ollama_chat/gpt-oss:20b",
        "ollama_chat/qwen3-coder:30b",
        "mistral/devstral-medium",
    ],
)
def test_temperature_is_still_sent_to_models_that_accept_it(model):
    assert ModelConfig(name="m", model=model).to_completion_kwargs()["temperature"] == 0.2


def test_ollama_models_send_their_context_size():
    local = ModelConfig(name="l", model="ollama_chat/qwen3:8b", context_window=32768)
    assert local.to_completion_kwargs()["num_ctx"] == 32768
    assert "num_ctx" not in ModelConfig(name="l", model="ollama_chat/x").to_completion_kwargs()
    cloud = ModelConfig(name="c", model="gpt-6.2-sol", context_window=200000)
    assert "num_ctx" not in cloud.to_completion_kwargs()


def test_built_in_cloud_models_send_no_temperature():
    models = default_models()
    assert set(models) == {"ollama", "openai", "anthropic", "gemini"}
    for name in ("openai", "anthropic", "gemini"):
        assert "temperature" not in models[name].to_completion_kwargs()
    assert models["ollama"].to_completion_kwargs()["num_ctx"] == 32768


# Capability lookup and the explanations built on it


def test_parse_show_response_reads_capabilities_and_context():
    caps = parse_show_response(
        {
            "capabilities": ["completion", "tools", "thinking"],
            "model_info": {"general.architecture": "qwen3", "qwen3.context_length": 40960},
        }
    )
    assert caps.tools and caps.thinking and caps.context_length == 40960
    plain = parse_show_response({"capabilities": ["completion"]})
    assert not plain.tools and not plain.thinking and plain.context_length is None
    assert parse_show_response({"model_info": {}}) is None


def _repl(model: ModelConfig, capabilities, show_thinking=True):
    repl = Repl.__new__(Repl)
    sink = io.StringIO()
    repl._renderer = Renderer(console=Console(file=sink, force_terminal=False, width=200))
    repl._config = SimpleNamespace(model=lambda: model)
    repl._capabilities = {model.model: capabilities}
    repl._no_reasoning_notified = set()
    repl._show_thinking = show_thinking
    repl._usage = UsageTracker()
    repl._usage.record(prompt_tokens=1, completion_tokens=1)
    return repl, sink


def test_non_reasoning_local_model_is_explained_once():
    model = ModelConfig(name="ollama", model="ollama_chat/devstral")
    caps = ModelCapabilities(frozenset({"completion", "tools"}))
    repl, sink = _repl(model, caps)
    repl._explain_empty_reasoning_up_front()
    repl._note_missing_reasoning()
    repl._note_missing_reasoning()
    output = sink.getvalue()
    assert output.count("devstral is not a reasoning model") == 1
    assert "qwen3" in output


def test_reasoning_capable_model_gets_no_up_front_note():
    model = ModelConfig(name="ollama", model="ollama_chat/qwen3:8b")
    caps = ModelCapabilities(frozenset({"completion", "tools", "thinking"}))
    repl, sink = _repl(model, caps)
    repl._explain_empty_reasoning_up_front()
    assert sink.getvalue() == ""
    # But a turn that really produced none is still explained.
    repl._note_missing_reasoning()
    assert "sent no reasoning this turn" in sink.getvalue()


def test_cloud_model_without_reasoning_effort_is_told_how_to_ask():
    model = ModelConfig(name="openai", model="gpt-6.2-sol")
    repl, sink = _repl(model, None)
    repl._note_missing_reasoning()
    assert 'reasoning_effort = "medium"' in sink.getvalue()
    assert "[models.openai]" in sink.getvalue()


def test_nothing_is_said_while_the_display_is_off():
    model = ModelConfig(name="ollama", model="ollama_chat/devstral")
    repl, sink = _repl(model, ModelCapabilities(frozenset({"tools"})), show_thinking=False)
    repl._note_missing_reasoning()
    assert sink.getvalue() == ""


def test_startup_warns_when_the_model_cannot_call_tools():
    model = ModelConfig(name="ollama", model="ollama_chat/tiny", context_window=64000)
    caps = ModelCapabilities(frozenset({"completion"}), context_length=8192)
    repl, sink = _repl(model, caps, show_thinking=False)
    repl._report_model_limits()
    output = sink.getvalue()
    assert "does not support tool calling" in output
    assert "supports at most 8192 tokens" in output


def test_renderer_counts_reasoning_even_while_hidden():
    renderer = Renderer(
        console=Console(file=io.StringIO(), force_terminal=False),
        thinking_visible=lambda: False,
    )
    renderer.stream_thinking("abc")
    renderer.stream_thinking("de")
    assert renderer.thinking_chars_received == 5
