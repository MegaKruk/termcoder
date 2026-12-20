"""Ask a local Ollama server what a model can do.

Ollama reports each model's capabilities (for example "tools" and "thinking")
and its maximum context length. termcoder uses that to explain two situations
that otherwise look like bugs: a model that never calls tools because it cannot,
and a reasoning display that stays empty because the model does not reason.

The lookup is a single local HTTP request with a short timeout. Any failure
(server not running, model not pulled, an older Ollama) yields None, and the
caller simply says nothing: this is advice, never a requirement.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from ..config import ModelConfig

_DEFAULT_API_BASE = "http://localhost:11434"
_TIMEOUT_S = 2.0


@dataclass(frozen=True)
class ModelCapabilities:
    """What a local model supports, as reported by Ollama."""

    capabilities: frozenset[str]
    context_length: int | None = None

    @property
    def tools(self) -> bool:
        return "tools" in self.capabilities

    @property
    def thinking(self) -> bool:
        return "thinking" in self.capabilities


def parse_show_response(data: dict) -> ModelCapabilities | None:
    """Build capabilities from the body of Ollama's ``/api/show`` response.

    Returns None when the response has no capability list, which is the case
    for Ollama versions that predate the field.
    """
    raw = data.get("capabilities")
    if not isinstance(raw, list):
        return None
    context_length = None
    for key, value in (data.get("model_info") or {}).items():
        if key.endswith(".context_length") and isinstance(value, int):
            context_length = value
            break
    return ModelCapabilities(
        capabilities=frozenset(str(item) for item in raw),
        context_length=context_length,
    )


def ollama_capabilities(config: ModelConfig) -> ModelCapabilities | None:
    """Look up a model's capabilities, or None if it cannot be determined."""
    name = config.ollama_model_name()
    if name is None:
        return None
    base = (config.api_base or _DEFAULT_API_BASE).rstrip("/")
    request = urllib.request.Request(
        f"{base}/api/show",
        data=json.dumps({"model": name}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError):
        return None
    if not isinstance(data, dict):
        return None
    return parse_show_response(data)


__all__ = ["ModelCapabilities", "ollama_capabilities", "parse_show_response"]
