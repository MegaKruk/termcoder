"""Application configuration.

Configuration is local-first and file-based. If a workspace contains a
``.termcoder/config.toml`` file it is merged over a small set of built-in
defaults. The defaults favor privacy: the active model is a local Ollama model
so the tool works without any cloud API key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from .errors import ConfigError

CONFIG_DIRNAME = ".termcoder"
CONFIG_FILENAME = "config.toml"
SESSIONS_DIRNAME = "sessions"
SNAPSHOTS_DIRNAME = "snapshots"
CACHE_DIRNAME = "cache"
OUTPUTS_DIRNAME = "outputs"
HISTORY_FILENAME = "repl_history"

# Model families that no longer accept sampling parameters such as
# temperature. Sending one is at best ignored with a deprecation warning on
# every call, and at worst rejected with an error:
#
# * Gemini 3 and later ("gemini/gemini-3.7-flash", "vertex_ai/gemini-4-carbon").
# * Claude 4.7 and later ("claude-opus-4-7", "claude-sonnet-5-5"), which accept
#   only the default values.
# * OpenAI reasoning models: GPT-5 and later, and the o-series.
_GEMINI_VERSION = re.compile(r"gemini-(\d+)")
_CLAUDE_VERSION = re.compile(r"claude-(?:opus|sonnet|haiku)-(\d+)(?:-(\d{1,2}))?(?!\d)")
_GPT_VERSION = re.compile(r"gpt-(\d+)")
_OPENAI_O_SERIES = re.compile(r"(?:^|/)o\d")

_GEMINI_SAMPLING_DEPRECATED_FROM = 3
_CLAUDE_SAMPLING_DEPRECATED_FROM = (4, 7)
_GPT_SAMPLING_DEPRECATED_FROM = 5

_OLLAMA_PREFIXES = ("ollama_chat/", "ollama/")


def _deprecates_sampling_params(model: str) -> bool:
    """Whether this model's provider no longer accepts sampling parameters.

    Detected from the model string rather than configured, so a user pointing
    termcoder at a new model gets clean requests without having to know about
    the change. Unrecognized models are assumed to accept sampling parameters,
    which is the safe default: the worst case is the previous behavior.
    """
    name = model.lower()
    match = _GEMINI_VERSION.search(name)
    if match is not None:
        return int(match.group(1)) >= _GEMINI_SAMPLING_DEPRECATED_FROM
    match = _CLAUDE_VERSION.search(name)
    if match is not None:
        version = (int(match.group(1)), int(match.group(2) or 0))
        return version >= _CLAUDE_SAMPLING_DEPRECATED_FROM
    if name.startswith(_OLLAMA_PREFIXES):
        # A local model with a similar name ("ollama_chat/gpt-oss") samples.
        return False
    match = _GPT_VERSION.search(name)
    if match is not None:
        return int(match.group(1)) >= _GPT_SAMPLING_DEPRECATED_FROM
    return _OPENAI_O_SERIES.search(name) is not None


@dataclass(frozen=True)
class ModelConfig:
    """Connection settings for a single language model, in LiteLLM terms.

    The ``model`` field is the LiteLLM model string, for example
    ``"ollama_chat/llama3.1"``, ``"gpt-4o"`` or
    ``"claude-3-5-sonnet-20241022"``. ``api_key_env`` names an environment
    variable rather than holding a secret directly, so keys never live in
    config files or memory dumps. ``reasoning_effort`` (one of "low", "medium"
    or "high") asks a reasoning-capable cloud model to return its thinking;
    leave it unset for models that emit reasoning on their own, such as local
    Ollama reasoning models.

    Setting ``temperature`` to nothing omits it from the request entirely.
    That is the right choice for model families that no longer accept sampling
    parameters; the common ones (Gemini 3+, Claude 4.7+, OpenAI GPT-5+ and
    o-series) are detected automatically, so they need no configuration.

    ``context_window`` is the token budget termcoder manages: compaction
    triggers against it, and for Ollama models it is also sent as ``num_ctx``,
    because Ollama otherwise picks a context size from the available memory
    (as little as 4096 tokens) and silently drops whatever does not fit.
    """

    name: str
    model: str
    api_base: str | None = None
    api_key_env: str | None = None
    temperature: float | None = 0.2
    max_tokens: int | None = None
    context_window: int | None = None
    cache_prompts: bool = True
    reasoning_effort: str | None = None

    def resolve_api_key(self) -> str | None:
        """Return the API key from the configured environment variable, if any."""
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env)

    def sends_temperature(self) -> bool:
        """Whether a temperature should be included in the request.

        It is dropped when the model reasons instead of sampling, when the
        user cleared it in config, or when the provider has deprecated it.
        """
        if self.reasoning_effort or self.temperature is None:
            return False
        return not _deprecates_sampling_params(self.model)

    def is_ollama(self) -> bool:
        """Whether this model is served by a local Ollama instance."""
        return self.model.lower().startswith(_OLLAMA_PREFIXES)

    def replayed_reasoning_fields(self) -> tuple[str, ...]:
        """Which reasoning fields to send back while a turn is in progress.

        A few providers need the model's reasoning returned alongside tool
        results within the same turn: Anthropic expects its signed thinking
        blocks back, and DeepSeek rejects the request when ``reasoning_content``
        is missing. Everyone else gets nothing replayed. That includes local
        Ollama models, whose guidance is to keep only the final answer in
        history, and OpenAI-style APIs, which do not accept these fields.
        """
        name = self.model.lower()
        if self.is_ollama():
            return ()
        if "claude" in name:
            return ("thinking_blocks",)
        if name.startswith(("deepseek/", "openrouter/")):
            return ("reasoning_content",)
        return ()

    def ollama_model_name(self) -> str | None:
        """The model name as Ollama knows it, or None for other providers."""
        if not self.is_ollama():
            return None
        return self.model.split("/", 1)[1]

    def to_completion_kwargs(self) -> dict:
        """Build the keyword arguments passed to the LiteLLM completion call.

        When ``reasoning_effort`` is set, the request opts in to provider
        reasoning and ``temperature`` is omitted, since reasoning models either
        reject a custom temperature or require it left at the default. LiteLLM
        maps ``reasoning_effort`` to each provider (for example an Anthropic
        thinking budget) and surfaces the reasoning as ``reasoning_content``.
        """
        kwargs: dict = {"model": self.model}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.sends_temperature():
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.is_ollama() and self.context_window:
            kwargs["num_ctx"] = self.context_window
        if self.api_base:
            kwargs["api_base"] = self.api_base
        key = self.resolve_api_key()
        if key:
            kwargs["api_key"] = key
        return kwargs


@dataclass(frozen=True)
class SandboxSettings:
    """Settings for running agent commands inside a sandbox container.

    ``backend`` is one of 'auto', 'podman', 'docker' or 'host'. With 'auto', a
    container engine is used when available and the host is the last resort.
    Network access is off by default so commands cannot reach out unless the
    user opts in (for example to install packages). ``read_only`` additionally
    mounts the container root filesystem read-only (with a writable /tmp),
    which hardens runs that only need to touch the workspace.
    """

    backend: str = "auto"
    image: str = "python:3.14-slim"
    network: bool = False
    memory: str = "1g"
    cpus: float = 2.0
    pids_limit: int = 256
    read_only: bool = False


@dataclass(frozen=True)
class CommandOutputSettings:
    """Settings for showing a command's terminal output to the user.

    The model always receives a command's output; this only controls whether
    the user sees it too. Off by default so the terminal stays compact, in
    which case only the exit code is shown. ``head_chars`` and ``tail_chars``
    bound how much of each stream (stdout, stderr) is printed: the first and
    the last that many characters, with the middle elided. Setting one of them
    to 0 shows only the other end; setting both to 0 removes the limit.
    """

    show: bool = False
    head_chars: int = 1500
    tail_chars: int = 1500

    def describe(self) -> str:
        """A short phrase for status lines, for example 'on (last 500 characters)'."""
        if not self.show:
            return "off"
        if self.head_chars and self.tail_chars:
            limit = f"first {self.head_chars} + last {self.tail_chars} characters"
        elif self.head_chars:
            limit = f"first {self.head_chars} characters"
        elif self.tail_chars:
            limit = f"last {self.tail_chars} characters"
        else:
            limit = "everything"
        return f"on ({limit} of each stream)"


@dataclass(frozen=True)
class ContextSettings:
    """Settings for token budgeting and conversation compaction.

    ``summary_model`` optionally names a configured model to write compaction
    summaries. The summary request is the largest single prompt the tool ever
    sends, so pointing it at a cheap model saves real money on cloud providers.
    When unset, the active model summarizes.

    Before compaction, old tool results can be cleared: once the context is
    fuller than ``clear_threshold``, the results of tool calls in all but the
    last ``clear_after_turns`` turns are replaced by short placeholders in
    what the model is sent. ``clear_tool_results`` switches that off and on.
    ``save_long_outputs`` controls whether the complete output of a command
    or external tool is written to a file when it has to be shortened.
    """

    auto_compact: bool = True
    compact_threshold: float = 0.8
    keep_recent_turns: int = 3
    summary_model: str | None = None
    clear_tool_results: bool = True
    clear_threshold: float = 0.6
    clear_after_turns: int = 3
    save_long_outputs: bool = True


@dataclass(frozen=True)
class RepoMapSettings:
    """Settings for the repository map injected into the system prompt.

    The map is built once per session (and on /map refresh) so the prompt
    prefix stays stable and cache-friendly. ``tokens`` is the budget the map
    is fitted into; Aider's long-standing default of about 1k tokens is a good
    balance of orientation value and cost.
    """

    enabled: bool = True
    tokens: int = 1024


@dataclass(frozen=True)
class MemorySettings:
    """Settings for project memory loaded from a markdown file.

    The first existing file from ``files`` is used. TERMCODER.md is the native
    name; AGENTS.md is recognized as a cross-tool fallback.
    """

    enabled: bool = True
    files: tuple[str, ...] = ("TERMCODER.md", "AGENTS.md")


@dataclass(frozen=True)
class WebSearchSettings:
    """Settings for the optional web search tool.

    Web search is off by default because it reaches the network. When enabled,
    the default provider is SearXNG, a self-hostable meta-search engine, so a
    local instance keeps queries private. ``api_base`` points at that instance;
    when empty, LiteLLM reads SEARXNG_API_BASE from the environment.
    """

    enabled: bool = False
    provider: str = "searxng"
    api_base: str = ""


@dataclass(frozen=True)
class SkillSettings:
    """Settings for Agent-Skills-style SKILL.md loading.

    Skills are discovered under each directory in ``directories``, resolved
    relative to the workspace. The default puts them in the workspace config
    directory so they travel with the project.
    """

    enabled: bool = True
    directories: tuple[str, ...] = (".termcoder/skills",)


@dataclass(frozen=True)
class SemanticSearchSettings:
    """Settings for optional local semantic code search.

    Off by default: it needs an embedding model (local Ollama by default, so
    code never leaves the machine) and adds an indexing step. When enabled, the
    workspace is chunked and embedded into a local LanceDB table, and a
    semantic_search tool lets the agent retrieve by meaning rather than exact
    text. Agentic grep (search_text) remains the primary tool; this helps on
    large codebases where the right keyword is not known.
    """

    enabled: bool = False
    model: str = "ollama/nomic-embed-text"
    api_base: str = ""
    max_results: int = 5
    auto_index: bool = True


@dataclass(frozen=True)
class RemoteSettings:
    """Settings for the optional LAN remote control server.

    Off by default. When enabled (in config or with the --remote flag), the
    session starts a small web server so a phone on the same network can watch
    the session, send messages, and answer approvals. An empty token means a
    fresh random one is generated for each session; setting a fixed token keeps
    the phone URL stable across sessions at the cost of reusing a secret.
    """

    enabled: bool = False
    host: str = "0.0.0.0"
    port: int = 8642
    token: str = ""


@dataclass(frozen=True)
class MCPServerConfig:
    """Connection settings for a single MCP server.

    A server is reached in one of two ways. With ``command`` it runs as a local
    subprocess (stdio transport): ``command`` plus ``args``, with an optional
    ``env`` and working directory. Keeping servers local is the
    privacy-preserving default. With ``url`` it is reached over Streamable
    HTTP, which sends tool arguments to that address; ``auth_token_env`` names
    an environment variable holding a bearer token for it.

    Only configure servers from trusted sources, since their tools are
    model-controlled. Every tool needs approval unless it is opted out:
    ``auto_approve`` lists tool names that run without asking, and
    ``trust_read_only`` lets tools the server itself marks read-only run
    without asking. That mark is the server's own claim, so only enable it for
    a server you trust. ``enabled_tools`` and ``disabled_tools`` limit which of
    the server's tools the agent sees at all.
    """

    name: str
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str = ""
    auth_token_env: str = ""
    enabled: bool = True
    startup_timeout: float = 30.0
    call_timeout: float = 120.0
    enabled_tools: tuple[str, ...] = ()
    disabled_tools: tuple[str, ...] = ()
    auto_approve: tuple[str, ...] = ()
    trust_read_only: bool = False

    def launch_description(self) -> str:
        """Exactly what connecting to this server does, for the user to review.

        Environment variable names are shown but not their values, which may
        be secrets.
        """
        if self.url:
            auth = f" (bearer token from ${self.auth_token_env})" if self.auth_token_env else ""
            return f"connect to {self.url}{auth}"
        parts = [self.command, *self.args]
        text = "run: " + " ".join(_quote_arg(part) for part in parts)
        if self.cwd:
            text += f"  (in {self.cwd})"
        if self.env:
            text += "  (sets " + ", ".join(sorted(self.env)) + ")"
        return text

    def launch_fingerprint(self) -> str:
        """A digest of everything that decides what connecting executes.

        Used to remember that the user approved this exact server definition,
        and to notice when it changes.
        """
        payload = json.dumps(
            [self.command, list(self.args), sorted(self.env.items()), self.cwd,
             self.url, self.auth_token_env],
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def allows_tool(self, tool_name: str) -> bool:
        """Whether the agent may see this tool at all."""
        if tool_name in self.disabled_tools:
            return False
        return not self.enabled_tools or tool_name in self.enabled_tools


def _quote_arg(value: str) -> str:
    """Quote an argument for display when it contains spaces or is empty."""
    if value and not any(ch.isspace() for ch in value):
        return value
    return json.dumps(value)


@dataclass(frozen=True)
class AppConfig:
    """Top-level runtime configuration for a single workspace."""

    workspace: Path
    config_dir: Path
    active_model: str
    models: dict[str, ModelConfig] = field(default_factory=dict)
    stream: bool = True
    max_tool_iterations: int = 25
    allow_run_command: bool = True
    enable_undo: bool = True
    show_usage: bool = True
    show_thinking: bool = False
    # How many read-only tool calls from one model step may run at the same
    # time. 1 runs them one after another.
    max_parallel_tools: int = 4
    # Whether Esc stops a running turn and typing during a turn is queued.
    interrupt_keys: bool = True
    # Whether the task-list tool is available from the start of a session.
    # It can also be switched on during a session with /todo.
    todo_tool: bool = False
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)
    command_output: CommandOutputSettings = field(
        default_factory=CommandOutputSettings
    )
    context: ContextSettings = field(default_factory=ContextSettings)
    repomap: RepoMapSettings = field(default_factory=RepoMapSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    web_search: WebSearchSettings = field(default_factory=WebSearchSettings)
    skills: SkillSettings = field(default_factory=SkillSettings)
    semantic_search: SemanticSearchSettings = field(
        default_factory=SemanticSearchSettings
    )
    mcp_servers: tuple[MCPServerConfig, ...] = ()
    remote: RemoteSettings = field(default_factory=RemoteSettings)

    def model(self) -> ModelConfig:
        """Return the currently selected model configuration."""
        try:
            return self.models[self.active_model]
        except KeyError as exc:
            available = ", ".join(sorted(self.models)) or "(none)"
            raise ConfigError(
                f"Active model '{self.active_model}' is not defined. "
                f"Available models: {available}."
            ) from exc

    def with_active_model(self, name: str) -> "AppConfig":
        """Return a copy of this config with a different active model selected."""
        if name not in self.models:
            available = ", ".join(sorted(self.models)) or "(none)"
            raise ConfigError(
                f"Unknown model '{name}'. Available models: {available}."
            )
        return replace(self, active_model=name)

    @property
    def sessions_dir(self) -> Path:
        """Directory holding per-chat session files for this workspace."""
        return self.config_dir / SESSIONS_DIRNAME

    @property
    def snapshots_dir(self) -> Path:
        """Directory holding file snapshots used for undo."""
        return self.config_dir / SNAPSHOTS_DIRNAME

    @property
    def outputs_dir(self) -> Path:
        """Directory holding long tool outputs saved for the model to read."""
        return self.config_dir / OUTPUTS_DIRNAME

    @property
    def cache_dir(self) -> Path:
        """Directory holding rebuildable caches such as the repo map tags."""
        return self.config_dir / CACHE_DIRNAME

    @property
    def history_path(self) -> Path:
        """File backing the REPL input history for this workspace."""
        return self.config_dir / HISTORY_FILENAME


# The context budget used for the built-in cloud models. Their real windows
# are around a million tokens, but a conversation that grows that far is slow
# and expensive on every single request; compaction against a smaller budget
# keeps sessions cheap. Raise context_window in config to use more.
_CLOUD_CONTEXT_BUDGET = 200_000


def default_models() -> dict[str, ModelConfig]:
    """Return the built-in model registry.

    Ollama is listed first and used as the default so the tool runs fully
    locally without any cloud credentials. Cloud providers are opt-in and only
    activate when their API key environment variable is set. Cloud models get
    no temperature: current model families accept only their default sampling
    settings.
    """
    return {
        "ollama": ModelConfig(
            name="ollama",
            model="ollama_chat/qwen3-coder:30b",
            api_base="http://localhost:11434",
            context_window=32768,
        ),
        "openai": ModelConfig(
            name="openai",
            model="gpt-6.2-sol",
            api_key_env="OPENAI_API_KEY",
            temperature=None,
            context_window=_CLOUD_CONTEXT_BUDGET,
        ),
        "anthropic": ModelConfig(
            name="anthropic",
            model="claude-sonnet-5-5",
            api_key_env="ANTHROPIC_API_KEY",
            temperature=None,
            context_window=_CLOUD_CONTEXT_BUDGET,
            reasoning_effort="medium",
        ),
        "gemini": ModelConfig(
            name="gemini",
            model="gemini/gemini-4-carbon",
            api_key_env="GEMINI_API_KEY",
            temperature=None,
            context_window=_CLOUD_CONTEXT_BUDGET,
        ),
    }


def _model_from_toml(name: str, raw: dict, fallback: ModelConfig | None) -> ModelConfig:
    """Build a ModelConfig from a TOML table, inheriting fields from a fallback."""
    base = fallback or ModelConfig(name=name, model=raw.get("model", ""))
    if not raw.get("model") and not base.model:
        raise ConfigError(f"Model '{name}' is missing the required 'model' field.")
    return ModelConfig(
        name=name,
        model=raw.get("model", base.model),
        api_base=raw.get("api_base", base.api_base),
        api_key_env=raw.get("api_key_env", base.api_key_env),
        temperature=raw.get("temperature", base.temperature),
        max_tokens=raw.get("max_tokens", base.max_tokens),
        context_window=raw.get("context_window", base.context_window),
        cache_prompts=bool(raw.get("cache_prompts", base.cache_prompts)),
        reasoning_effort=raw.get("reasoning_effort", base.reasoning_effort),
    )


def _sandbox_from_toml(raw: dict) -> SandboxSettings:
    """Build SandboxSettings from a TOML table, falling back to defaults."""
    base = SandboxSettings()
    return SandboxSettings(
        backend=str(raw.get("backend", base.backend)),
        image=str(raw.get("image", base.image)),
        network=bool(raw.get("network", base.network)),
        memory=str(raw.get("memory", base.memory)),
        cpus=float(raw.get("cpus", base.cpus)),
        pids_limit=int(raw.get("pids_limit", base.pids_limit)),
        read_only=bool(raw.get("read_only", base.read_only)),
    )


def _command_output_from_toml(raw: dict) -> CommandOutputSettings:
    """Build CommandOutputSettings from a TOML table, falling back to defaults."""
    base = CommandOutputSettings()
    head = int(raw.get("head_chars", base.head_chars))
    tail = int(raw.get("tail_chars", base.tail_chars))
    if head < 0 or tail < 0:
        raise ConfigError(
            "command_output.head_chars and tail_chars must be 0 or greater."
        )
    return CommandOutputSettings(
        show=bool(raw.get("show", base.show)), head_chars=head, tail_chars=tail
    )


def _repomap_from_toml(raw: dict) -> RepoMapSettings:
    """Build RepoMapSettings from a TOML table, falling back to defaults."""
    base = RepoMapSettings()
    return RepoMapSettings(
        enabled=bool(raw.get("enabled", base.enabled)),
        tokens=int(raw.get("tokens", base.tokens)),
    )


def _memory_from_toml(raw: dict) -> MemorySettings:
    """Build MemorySettings from a TOML table, falling back to defaults."""
    base = MemorySettings()
    files = raw.get("files", list(base.files))
    if isinstance(files, str):
        files = [files]
    return MemorySettings(
        enabled=bool(raw.get("enabled", base.enabled)),
        files=tuple(str(name) for name in files if str(name).strip()),
    )


def _context_from_toml(raw: dict) -> ContextSettings:
    """Build ContextSettings from a TOML table, falling back to defaults."""
    base = ContextSettings()
    summary_model = raw.get("summary_model", base.summary_model)
    return ContextSettings(
        auto_compact=bool(raw.get("auto_compact", base.auto_compact)),
        compact_threshold=float(raw.get("compact_threshold", base.compact_threshold)),
        keep_recent_turns=int(raw.get("keep_recent_turns", base.keep_recent_turns)),
        summary_model=str(summary_model) if summary_model else None,
        clear_tool_results=bool(raw.get("clear_tool_results", base.clear_tool_results)),
        clear_threshold=_fraction(
            raw.get("clear_threshold", base.clear_threshold), "context.clear_threshold"
        ),
        clear_after_turns=_at_least_one(
            raw.get("clear_after_turns", base.clear_after_turns),
            "context.clear_after_turns",
        ),
        save_long_outputs=bool(raw.get("save_long_outputs", base.save_long_outputs)),
    )


def _fraction(value: object, name: str) -> float:
    """Read a setting that must be a fraction above 0 and at most 1."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a number between 0 and 1.") from exc
    if not 0 < number <= 1:
        raise ConfigError(f"{name} must be above 0 and at most 1.")
    return number


def _at_least_one(value: object, name: str) -> int:
    """Read a setting that must be a whole number of 1 or more."""
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a whole number.") from exc
    if number < 1:
        raise ConfigError(f"{name} must be 1 or more.")
    return number


def _web_search_from_toml(raw: dict) -> WebSearchSettings:
    """Build WebSearchSettings from a TOML table, falling back to defaults."""
    base = WebSearchSettings()
    return WebSearchSettings(
        enabled=bool(raw.get("enabled", base.enabled)),
        provider=str(raw.get("provider", base.provider)),
        api_base=str(raw.get("api_base", base.api_base)),
    )


def _skills_from_toml(raw: dict) -> SkillSettings:
    """Build SkillSettings from a TOML table, falling back to defaults."""
    base = SkillSettings()
    directories = raw.get("directories", list(base.directories))
    if isinstance(directories, str):
        directories = [directories]
    return SkillSettings(
        enabled=bool(raw.get("enabled", base.enabled)),
        directories=tuple(
            str(name) for name in directories if str(name).strip()
        ),
    )


def _semantic_search_from_toml(raw: dict) -> SemanticSearchSettings:
    """Build SemanticSearchSettings from a TOML table, falling back to defaults."""
    base = SemanticSearchSettings()
    return SemanticSearchSettings(
        enabled=bool(raw.get("enabled", base.enabled)),
        model=str(raw.get("model", base.model)),
        api_base=str(raw.get("api_base", base.api_base)),
        max_results=int(raw.get("max_results", base.max_results)),
        auto_index=bool(raw.get("auto_index", base.auto_index)),
    )


def _remote_from_toml(raw: dict) -> RemoteSettings:
    return RemoteSettings(
        enabled=bool(raw.get("enabled", False)),
        host=str(raw.get("host", "0.0.0.0")),
        port=int(raw.get("port", 8642)),
        token=str(raw.get("token", "")),
    )


def _mcp_servers_from_toml(raw: object) -> tuple[MCPServerConfig, ...]:
    """Build MCP server configs from a list of TOML tables.

    Each table needs a ``name`` and either a ``command`` or a ``url``; malformed
    entries raise a ConfigError so problems surface at load time rather than
    during a session.
    """
    if not raw:
        return ()
    if isinstance(raw, dict):
        raise ConfigError(
            "mcp_servers must be a list of server tables. In TOML, write each "
            "server with a double-bracket header '[[mcp_servers]]', not a "
            "single-bracket '[mcp_servers]'."
        )
    if not isinstance(raw, list):
        raise ConfigError("mcp_servers must be a list of server tables.")
    servers: list[MCPServerConfig] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise ConfigError("Each MCP server must be a table of settings.")
        name = str(entry.get("name", "")).strip()
        command = str(entry.get("command", "")).strip()
        url = str(entry.get("url", "")).strip()
        if not name:
            raise ConfigError("Each MCP server needs a name.")
        if name in seen:
            raise ConfigError(f"MCP server name '{name}' is used more than once.")
        seen.add(name)
        if bool(command) == bool(url):
            raise ConfigError(
                f"MCP server '{name}' needs either a command (to run it locally) "
                "or a url (to connect over HTTP), and not both."
            )
        if url and not url.lower().startswith(("http://", "https://")):
            raise ConfigError(
                f"MCP server '{name}' url must start with http:// or https://."
            )
        env = entry.get("env", {})
        if not isinstance(env, dict):
            raise ConfigError(f"MCP server '{name}' env must be a table.")
        servers.append(
            MCPServerConfig(
                name=name,
                command=command,
                args=_string_tuple(entry.get("args", [])),
                env={str(key): str(value) for key, value in env.items()},
                cwd=str(entry["cwd"]) if entry.get("cwd") else None,
                url=url,
                auth_token_env=str(entry.get("auth_token_env", "")).strip(),
                enabled=bool(entry.get("enabled", True)),
                startup_timeout=float(entry.get("startup_timeout", 30.0)),
                call_timeout=float(entry.get("call_timeout", 120.0)),
                enabled_tools=_string_tuple(entry.get("enabled_tools", [])),
                disabled_tools=_string_tuple(entry.get("disabled_tools", [])),
                auto_approve=_string_tuple(entry.get("auto_approve", [])),
                trust_read_only=bool(entry.get("trust_read_only", False)),
            )
        )
    return tuple(servers)


def _string_tuple(value: object) -> tuple[str, ...]:
    """Accept a TOML string or list of strings as a tuple of strings."""
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value)


def load_config(workspace: Path, model_override: str | None = None) -> AppConfig:
    """Load configuration for a workspace, merging file settings over defaults.

    The workspace directory must already exist. The ``.termcoder`` config
    directory is created on demand by the callers that need it.
    """
    workspace = Path(workspace).resolve(strict=True)
    config_dir = workspace / CONFIG_DIRNAME

    data: dict = {}
    config_path = config_dir / CONFIG_FILENAME
    if config_path.is_file():
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)

    models = default_models()
    for name, raw in (data.get("models") or {}).items():
        if not isinstance(raw, dict):
            raise ConfigError(f"Model '{name}' must be a table of settings.")
        models[name] = _model_from_toml(name, raw, models.get(name))

    active = model_override or data.get("active_model") or "ollama"

    return AppConfig(
        workspace=workspace,
        config_dir=config_dir,
        active_model=active,
        models=models,
        stream=bool(data.get("stream", True)),
        max_tool_iterations=int(data.get("max_tool_iterations", 25)),
        allow_run_command=bool(data.get("allow_run_command", True)),
        enable_undo=bool(data.get("enable_undo", True)),
        show_usage=bool(data.get("show_usage", True)),
        show_thinking=bool(data.get("show_thinking", False)),
        max_parallel_tools=_at_least_one(
            data.get("max_parallel_tools", 4), "max_parallel_tools"
        ),
        interrupt_keys=bool(data.get("interrupt_keys", True)),
        todo_tool=bool(data.get("todo_tool", False)),
        sandbox=_sandbox_from_toml(data.get("sandbox") or {}),
        command_output=_command_output_from_toml(data.get("command_output") or {}),
        context=_context_from_toml(data.get("context") or {}),
        repomap=_repomap_from_toml(data.get("repomap") or {}),
        memory=_memory_from_toml(data.get("memory") or {}),
        web_search=_web_search_from_toml(data.get("web_search") or {}),
        skills=_skills_from_toml(data.get("skills") or {}),
        semantic_search=_semantic_search_from_toml(data.get("semantic_search") or {}),
        mcp_servers=_mcp_servers_from_toml(data.get("mcp_servers")),
        remote=_remote_from_toml(data.get("remote") or {}),
    )
