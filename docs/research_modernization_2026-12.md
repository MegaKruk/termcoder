# termcoder modernization research, December 2026

**Question, as interpreted:** what changed between roughly June and December 2026 in the MCP specification and Python SDK, LiteLLM and model reasoning output, coding-agent harness practice, and termcoder's dependencies, and what should termcoder's modernization pass change as a result. It is written for a developer whose knowledge stops at mid-2026. Research date: 2026-12-20.

Conventions: "verified" means the claim was read on the cited primary page (by a research worker or re-checked during writing). "Inference" or "recommendation" marks my own reasoning. Where a fact was checked against termcoder's own source or its installed packages, the file is named.

---

## 1. Summary: the changes that matter most, ranked

1. **LiteLLM: upgrade and pin defensively now.** Two PyPI supply-chain compromises hit LiteLLM in 2026: 1.82.7 and 1.82.8 on 2026-03-24 [47], and 1.107.0 on 2026-10-21, which shipped credential-stealing malware that persists through `.pth` and `sitecustomize.py` [45][46]. termcoder's constraint `>=1.55,<2` admits all three. The installed 1.83.7 is clean, but it is outside LiteLLM's support window, which covers only the four newest minor lines [48]. Latest stable is **1.114.2 (2026-12-19)** [43]. Recommended: `litellm>=1.114.2,!=1.107.0,<2` plus a hashed lockfile.
2. **Built-in default models are broken, and so is `temperature=0.2` on new Claude models.** `claude-3-5-sonnet-20241022` was retired on 2025-10-28 and now returns 404 [87]. `gpt-4o` shuts down on 2027-01-14 [89]. Claude 4.7 and later accept only default sampling values [84], so termcoder's default `temperature: 0.2` will fail on `claude-sonnet-5-5`. Under API version `2026-10-21`, sending `temperature` at all is a 400 [83]. New defaults are in section 5.2.
3. **MCP spec 2026-07-28 is a breaking, stateless redesign.** It removes `initialize`, sessions, `ping` and server-initiated requests, and adds `server/discover`, per-request `_meta`, Multi Round-Trip Requests and a required `resultType`. It also deprecates Roots, Sampling, Logging and HTTP+SSE [1]. Modern-only clients cannot talk to legacy servers, so a client must be dual-era [2].
4. **MCP Python SDK 2.x is stable: 2.0.0 shipped 2026-07-28 and the latest is 2.4.0 (2026-12-18)** [14]. It brings snake_case attributes, `McpError`→`MCPError`, `call_tool` raising on JSON-RPC errors, float-second timeouts, and a new high-level `mcp.Client` that negotiates both protocol eras automatically [15][16]. The 1.x line (latest 1.30.0, 2026-09-07) gets only critical fixes, with no stated end date [14][23]. Recommendation: migrate to `mcp>=2.4,<3` using `Client(mode="auto")`.
5. **termcoder's MCP client has a latent task-affinity bug.** It enters the transport and session context managers in one `run_coroutine_threadsafe` task and exits them in another (`src/termcoder/mcp/client.py`, `open()` and `close()`). In SDK 2.x both `Client` and `ClientSession` hold anyio task groups, which must be exited by the task that entered them [21]. The rewrite should run one long-lived task per server.
6. **The local `/thinking` bug is mostly a model problem, plus a detection gap.** The installed LiteLLM 1.83.7 already maps Ollama's `message.thinking` to `delta.reasoning_content` when streaming (verified in `site-packages/litellm/llms/ollama/chat/transformation.py`, lines 500–535). Ollama enables thinking by default for thinking-capable models when `think` is omitted [63][66]. But termcoder's stale and typical local models never reason: Devstral, Devstral Small 2, Qwen3-Coder and llama3.1 carry no "thinking" capability on the Ollama library [69][70][71]. The fix is to check `/api/show` capabilities and tell the user. Also read `reasoning` (Ollama `/v1`, vLLM, OpenRouter) as well as `reasoning_content`, and send `reasoning_effort` for Claude 5.x, whose thinking is otherwise returned blank [85].
7. **Stripping reasoning breaks some providers in tool loops.** Anthropic requires thinking blocks to accompany `tool_use` on the follow-up request [81]. DeepSeek thinking mode returns 400 if `reasoning_content` is not passed back when tools are used [82]. Qwen3, by contrast, recommends stripping it [80]. termcoder should keep reasoning on assistant messages at least within the current turn's tool loop.
8. **Ollama's default context is now VRAM-tiered: 4k below 24 GiB, 32k at 24–48 GiB, 256k at 48 GiB and above.** Ollama recommends at least 64000 tokens for coding agents [68]. termcoder should send `num_ctx` explicitly, or it will silently truncate on typical GPUs.
9. **Dependencies are mostly safe bumps, with a few traps:**
   - Keep `tree-sitter-language-pack` on 0.13.0, because 1.x and 2.x still download parsers on first use [129].
   - `tree-sitter` can go to 0.27.0 after a smoke test [126][128].
   - Starlette's TestClient now wants `httpx2`, a Pydantic-maintained fork of httpx 0.28.1 [134][136].
   - python-dateutil jumped to 4.0.0 [122].
   - typer 0.29 removed `click_type` [121].
   - websockets is at 17.x [125].
10. **Harness practice moved toward interruption and steering, output budgets, context-isolating sub-agents, plan and todo state, and hooks.** For a small local-first harness, the highest-value gaps are Esc-interrupt with queued messages, local tool-call repair with capability detection, and head-and-tail output budgets that spill large output to a file (section 4.3).

---

## 2. MCP

### 2.1 Specification: what changed since 2025-11-25

The current dated revision is **2026-07-28**. The draft changelog after it has only two items: Client ID Metadata Documents (CIMD) move to IETF draft-03, and `_meta` is restored on some elicitation and sampling params [10]. The next revision is targeted for **2027-03-30**, replacing an earlier December 2026 target, with a six-month cadence after that [11][12].

Major changes in 2026-07-28, verbatim from the official changelog where quoted [1]:

| Change | SEP | What a stdio tools client must know |
|---|---|---|
| Sessions and `Mcp-Session-Id` removed | SEP-2567 | "List endpoints (`tools/list`, ...) no longer vary per-connection." Cross-call state moves to server-minted handles passed as tool arguments. |
| `initialize` handshake removed | SEP-2575 | "Every request now carries its protocol version and client capabilities in `_meta` (`io.modelcontextprotocol/protocolVersion`, `io.modelcontextprotocol/clientCapabilities`)." Clients SHOULD send `io.modelcontextprotocol/clientInfo`. |
| `server/discover` added | SEP-2575 | Servers MUST implement it. It returns `supportedVersions`, `capabilities`, optional `instructions` and `ttlMs`/`cacheScope` [4]. Clients may use it as a stdio compatibility probe. |
| `subscriptions/listen` | SEP-2575 | Replaces the HTTP GET stream and `resources/subscribe`. `notifications/tools/list_changed` now arrives only on a listen stream opened with `toolsListChanged: true`. |
| `ping`, `logging/setLevel`, `notifications/roots/list_changed` removed | SEP-2575 | Log level becomes per-request `_meta`. |
| Tasks moved to an extension | SEP-2663 | `io.modelcontextprotocol/tasks`; `tasks/result` replaced by polling `tasks/get`. |
| Multi Round-Trip Requests (MRTR) | SEP-2322 | Server-initiated `elicitation/create`, `sampling/createMessage` and `roots/list` are gone. The server returns `resultType: "input_required"` with `inputRequests`, and the client retries with `inputResponses` [6]. |
| `resultType` required on all results | SEP-2322 | "Clients MUST treat results from earlier-protocol servers that omit the field as `"complete"`." |
| SSE resumability removed | SEP-2575 | Streamable HTTP only. |

Minor changes relevant to termcoder [1]:

- Tool lists SHOULD come back in deterministic order, to help caching.
- `inputSchema` and `outputSchema` accept any JSON Schema 2020-12 keyword, and `structuredContent` may be any JSON value (SEP-2106).
- List results carry `ttlMs` and `cacheScope` (SEP-2549).
- MCP-reserved error codes were renumbered. `UnsupportedProtocolVersion` is now -32022.

**Deprecated, with a minimum 12-month window** [1]:

- Roots, Sampling and Logging (SEP-2577). The suggested replacements are "pass directories or files via tool parameters", "integrate directly with LLM provider APIs", and "log to `stderr`".
- The HTTP+SSE transport.
- OAuth Dynamic Client Registration (DCR), in favour of CIMD.

**Unchanged for stdio** [3]:

- Framing is newline-delimited JSON-RPC, and stderr is free-form logging.
- Cancellation is `notifications/cancelled`.
- Shutdown is: close stdin, then SIGTERM, then SIGKILL.
- On a crash the client SHOULD restart the server and may retry in-flight requests.
- Stdio servers take credentials from the environment, not OAuth.

**Tool features that still exist** [5]:

- `outputSchema` and `structuredContent`. A tool returning structured content "SHOULD also return the serialized JSON in a TextContent block".
- Tool `annotations`. "Clients MUST consider tool annotations to be untrusted unless they come from trusted servers."
- `resource_link` content, `title` and `icons`.
- `isError` for tool-execution errors.
- Pagination via `cursor` and `nextCursor`.
- Elicitation keeps form and URL modes, now delivered through MRTR [7].

**Backward compatibility** [2]:

- On stdio a client "SHOULD probe with `server/discover` before sending any other request".
  - A `DiscoverResult` means a modern server.
  - A recognised modern error means modern with no version overlap, and the client must not fall back.
  - Any other error or a timeout means legacy, so fall back to `initialize`. The fallback "MUST NOT be keyed to one specific error code".
- A modern-only client talking to a legacy server "Fails". A dual-era client works.
- In practice the SDK's `Client(mode="auto")` implements all of this (section 2.2).

**Streamable HTTP and authorization, for later** [8][9]:

- Streamable HTTP is POST-only. It requires `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name` headers and has no GET stream.
- Authorization prefers CIMD, then pre-registration, then DCR (deprecated).
- Clients MUST validate `iss` when it is present (SEP-2468).
- RFC 9728 and RFC 8707 plus PKCE are unchanged.

### 2.2 Python SDK: versions and status

Verified on PyPI [14]:

- **Latest is 2.4.0, released 2026-12-18, with Requires-Python >=3.11.**
- The 2.x line: 2.3.0 (2026-10-02), 2.2.0 (2026-09-07), 2.1.1 (2026-08-25), 2.1.0 (2026-08-24), 2.0.1 (2026-08-26, a backport) and 2.0.0 (2026-07-28). Pre-releases began with 2.0.0a1 on 2026-06-11.
- **Latest 1.x is 1.30.0, released 2026-09-07.** termcoder's installed 1.27.2 is from 2026-05-29.
- The v1.x branch "remains supported for existing deployments and continues to receive critical bug fixes and security patches", with no end date stated [23][24].
- Since 2.0.0, plain `pip install mcp` installs 2.x [25].

Release notes worth knowing [25]:

- 2.1.0: `Client` accepts `StdioServerParameters`.
- 2.3.0: requires `httpx2>=2.10.0`, and stops sending empty `_meta` and `params`.
- 2.4.0: adds an OAuth client, client middleware and `MCPError` subclasses for transport failures, and drops Python 3.10.

Downstream breakage was real. langchain-mcp-adapters broke on fresh installs that resolved mcp 2.0.0 (`ImportError: cannot import name 'RequestContext'`) and had to add a `<2` cap [27]. One 2.x stdio hang on Windows with CPython 3.14 was closed "Not planned" and attributed to the venv launcher holding the pipe [26]. That one matters for termcoder's Windows 11 target.

### 2.3 SDK migration: what breaks for termcoder's client

These items are verified against the migration guide [15] and the SDK source at tag v2.4.0 [21][22]:

| termcoder today (1.27) | 2.x |
|---|---|
| `tool.inputSchema` | `tool.input_schema`. All attribute access is snake_case: "Constructor kwargs in camelCase still work. Attribute access must be snake_case." The wire format is unchanged [15]. |
| `result.isError` | `result.is_error`. JSON-RPC error responses now **raise** `MCPError`; tool-level failures still return `is_error=True` [15][17]. |
| `McpError`, `e.error.message` | `MCPError` (from `mcp`), `e.message`, `e.code`, `e.data` [15]. Subclasses are `ConnectionClosedError` and `RequestTimeoutError` [17]. |
| `stdio_client` + `ClientSession` + `initialize()` | Still available, but "a lowlevel `ClientSession` you initialize yourself always uses the pre-2026 handshake". `ClientSession.discover()` is the explicit 2026-07-28 entry point. The recommended path is `mcp.Client`, which defaults to `mode='auto'` ("probes `server/discover` and falls back to the initialize handshake") [15]. |
| `list_tools()` once, unpaginated | `Client.list_tools(*, cursor=None, meta=None, cache_mode="use")` does **not** auto-paginate. Loop on `next_cursor`. `ClientSession.list_tools` takes `params=PaginatedRequestParams(cursor=...)` instead [15][21]. |
| `timedelta` timeouts | Plain float seconds [15]. |
| `get_server_capabilities()` | Removed. Use `server_capabilities`, `server_info`, `instructions` and `protocol_version` [15]. |
| Content blocks | Classes come from `mcp.types` (re-exported from the new `mcp_types` distribution). Discriminators are `text`, `image`, `audio`, `resource_link` and `resource`. Images carry `data` (base64) and `mime_type` [21]. |
| Tool annotations ignored | `tool.annotations` is `ToolAnnotations` with `title`, `read_only_hint`, `destructive_hint`, `idempotent_hint` and `open_world_hint` [21]. |

Other 2.x behaviour to plan for:

- **`Client` constructor (a dataclass).** It takes the server positionally, then keyword-only arguments, including `read_timeout_seconds`, `elicitation_callback`, `message_handler`, `client_info`, `mode`, `validate_tool_results=True`, `middleware` and `cache` [21].
- **Output validation.** `call_tool` validates `structured_content` against `output_schema` and raises `RuntimeError` on a mismatch [17].
- **List caching.** `list_tools` results are cached by default; `cache_mode` bypasses the cache [21].
- **`list_changed` on modern servers.** Use `async with client.listen(tools_list_changed=True) as sub: async for event in sub:`, then re-fetch the list [19].
- **`list_changed` on legacy servers.** `listen()` raises `ListenNotSupportedError`. Notifications appear to reach `message_handler`. That conclusion comes from a reading of the source and is not documented.
- **Stdio environment.** "The child does **not** inherit your environment." On POSIX the allow-list is `HOME, LOGNAME, PATH, SHELL, TERM, USER`, and `env=` merges on top [18][22]. This is the same as v1.
- **`StdioServerParameters` fields.** They are `command`, `args`, `env`, `cwd`, `encoding` and `encoding_error_handler` [22].
- **Shutdown.** A server that exits gracefully leaves its own children alive on POSIX, while a hung server is killed together with its process group [15].
- **Deprecation warnings.** Roots, Sampling and Logging emit `MCPDeprecationWarning`, which is visible by default [15].
- **No sync API exists.** Neither the docs nor the source address threaded use [16][21].

Before (termcoder today, `src/termcoder/mcp/client.py`):

```python
read, write = await self._exit_stack.enter_async_context(stdio_client(params))
session = await self._exit_stack.enter_async_context(ClientSession(read, write))
await session.initialize()
listed = await session.list_tools()
... tool.inputSchema ...
result = await self._session.call_tool(tool_name, arguments)
if getattr(result, "isError", False): ...
```

After. This is the official minimal stdio example, verbatim [18]:

```python
from mcp import Client, StdioServerParameters

server = StdioServerParameters(
    command="uv",
    args=["run", "server.py"],
    env={"BOOKSHOP_API_KEY": "secret"},
)

async def main() -> None:
    async with Client(server) as client:
        result = await client.list_tools()
        print([tool.name for tool in result.tools])
```

The sketch below adapts that example to termcoder's background-loop design. It is my code built on the verified signatures above, not an official example. The key point is that one task owns the `async with` for the life of the server.

```python
from mcp import Client, MCPError, StdioServerParameters

async def _serve(self, ready, jobs: asyncio.Queue):
    params = StdioServerParameters(command=cfg.command, args=list(cfg.args),
                                   env=dict(cfg.env) or None, cwd=cfg.cwd or None)
    async with Client(params, read_timeout_seconds=self._call_timeout) as client:
        tools, cursor = [], None
        while True:                                   # list_tools does not auto-paginate
            page = await client.list_tools(cursor=cursor)
            tools.extend(page.tools)
            if (cursor := page.next_cursor) is None:
                break
        ready.set_result((tools, client.instructions, client.protocol_version))
        while (job := await jobs.get()) is not None:  # None = shut down, same task exits
            name, args, fut = job
            try:
                fut.set_result(await client.call_tool(name, args))
            except Exception as exc:                  # MCPError, RequestTimeoutError, ...
                fut.set_exception(exc)
```

Callers on the sync side would enqueue jobs via `loop.call_soon_threadsafe(jobs.put_nowait, ...)` and block on a `concurrent.futures.Future`. Result handling then reads `result.is_error`, renders `result.content` blocks by type, and falls back to `result.structured_content` when no text block is present.

**Version choice (recommendation).** Move to `mcp>=2.4,<3`. Staying on `>=1.27,<2` still works against both legacy and modern servers, because modern servers may serve both eras. But a modern-only server fails against a 1.x client [2], and 1.x gets only critical fixes. If the migration must wait, at least raise the floor to 1.30.0.

### 2.4 What current hosts implement

The facts in this table come from official docs fetched in December 2026 unless marked.

| Capability | Claude Code [28] | Codex CLI [29] | Gemini CLI [30] | OpenCode [31] |
|---|---|---|---|---|
| Transports | stdio, Streamable HTTP; "The SSE ... transport is deprecated" | stdio, Streamable HTTP | stdio, SSE, Streamable HTTP | stdio, Streamable HTTP |
| OAuth | Yes, CIMD and DCR | Yes, CIMD and DCR | Yes (`/mcp auth`) | Yes, CIMD then DCR |
| Per-tool allow/deny | Permission rules `mcp__server__tool` | `enabled_tools`, `disabled_tools` | `includeTools`, `excludeTools`; `trust: true` skips prompts | Permission patterns |
| Annotations | `readOnlyHint` lets read-only calls run in parallel; `idempotentHint` allows a retry; no approval skip documented | `default_tools_approval_mode = "writes"`: "prompts for tools that aren't marked read-only" | not documented | not documented |
| Output limits | Warning at 10,000 tokens; default max 25,000 tokens (`MAX_MCP_OUTPUT_TOKENS`); text over 50,000 chars saved to a file and replaced by its path; error text over about 11,000 chars kept as head 5,000 + tail 5,000 (verified) | per-tool `output_token_limit` (config reference) | `truncateToolOutputThreshold` 40,000 chars [116] | not documented |
| Deferred tools / tool search | On by default: "Only tool names and server instructions load at session start" | "MCP tools now use tool search by default" (v0.143.0, release notes) | not documented | "Code Mode is the default" |
| Server instructions | Loaded, capped at 4,096 chars | — | "appended to the system instructions" | "added to the system prompt" |
| `list_changed` | Re-fetches; v2 runtime holds a listen stream | Implied by 2026 client support (v0.147.0) | Older changelog only (weak) | not documented |
| Elicitation | Form and URL | "strict automatic review for MCP elicitations" (v0.147.0) | not documented | Yes |
| Timeouts | `MCP_TIMEOUT` 60 s startup; per-server `timeout` | startup 10 s, tool 60 s | tool 10 min | startup 30 s |

Cline uses a per-server `autoApprove` list of tool names [32]. Cursor's CLI advertises form elicitation but declines every request: staff wrote on 2026-11-06, "In the CLI there's no way to answer a form today" [33]. **No host found skips approval purely on `readOnlyHint` from an untrusted server.** Codex's `writes` mode is the closest case. Sampling support was not documented by any host examined.

The **code-execution pattern** presents MCP tools as a code API that the model scripts against, instead of loading every tool definition into the context. It started with Cloudflare's Code Mode in September 2025 and Anthropic's November 2025 post, which reported a drop "from 150,000 tokens to 2,000 tokens" [34][36]. OpenCode now uses it by default [31]. Claude Code and Codex instead use deferred loading with tool search [28][35].

### 2.5 Security guidance

The official Security Best Practices page for 2026-07-28 covers confused deputy, token passthrough, SSRF, state-handle hijacking, local server compromise, mix-up attacks and CIMD trust [37]. It **does not** cover tool poisoning, rug pulls or injection through tool results. The relevant MUST for termcoder is this: a client that supports one-click local server configuration "MUST implement proper consent mechanisms prior to executing commands" and should show "the exact command that will be executed, without truncation" [37]. The tools page requires disambiguation by a server identifier and warns that `serverInfo.name` "SHOULD NOT be relied upon" [5].

The OWASP MCP Security Cheat Sheet (undated) is the most actionable source [38]:

- "Pin reviewed tool definitions using cryptographic hashes and require review when they change."
- Inspect descriptions and schemas before approval.
- "Treat every tool response as untrusted data."
- Sandbox local servers.
- Never let model-crafted text bypass the confirmation UI.

Incidents behind this guidance:

- **Cursor MCPoison (CVE-2025-54136, July 2025).** An approved config was silently swapped. The fix re-prompts on every config change [40].
- **Claude Code project-settings auto-approval (CVE-2026-21852).** This report comes through The Register only, and dates and severities vary between sources [41].
- **OX Security's April 2026 report on SDK stdio "RCE by design".** The SDK passes config values straight to process execution, and Anthropic called this expected behaviour. This report comes through a CSA research note [42].

Simon Willison's "lethal trifecta" (private data, untrusted content, external communication) remains the standard framing for this threat [39].

**Minimal mitigation set for termcoder.** This is my recommendation, built from [5][37][38][40]:

1. **Treat MCP server config as code.**
   - Load servers only from user config, never from repository files, unless the user approves separately.
   - Show the exact command, arguments and environment variable names before the first launch.
   - Re-prompt whenever any of these change.
2. **Pin tool definitions.**
   - Hash the canonical JSON of each tool (name, description, input_schema, output_schema, annotations) per server.
   - On a re-list or `list_changed`, disable any tool whose hash changed until the user re-approves it.
   - Show the full description and schema at first approval, and strip or flag zero-width and bidirectional characters.
3. **Namespace tools by the user's config key, not `serverInfo.name`.** termcoder's `mcp_<server>_<tool>` scheme is correct if `<server>` is the config key. Also reject duplicate names after namespacing.
4. **Treat results as untrusted data.**
   - Wrap results in clear delimiters.
   - Cap their size (section 2.6).
   - Show exact arguments in the approval prompt, because arguments are the exfiltration channel.
5. **Use annotations only from servers the user marked trusted.** Even then, use `read_only_hint` only to change the default approval scope, not to skip approval for untrusted servers.
6. **Pass a minimal environment.**
   - Keep the SDK's default env allow-list (it already applies).
   - Encourage pinned `uvx`/`npx` package versions.
   - Optionally run servers in the same Podman sandbox used for commands.

### 2.6 Recommended MCP client feature set for termcoder

This is my recommendation for a local-first harness with an approval gate.

**Do in the modernization pass:**

- Migrate to SDK 2.x `Client(mode="auto")`, which gives dual-era support for free.
- Run one owner task per server.
- Paginate `list_tools`.
- Use server `instructions`, capped (Claude Code uses 4,096 characters) and labelled as coming from the server.
- Render all content types:
  - text as is;
  - `structured_content` as JSON when there is no text block;
  - images saved to a file, with the path given to the model, or passed to vision models;
  - `resource_link` as URI plus name;
  - embedded text resources inline, and blobs as files.
- Cap output with spill-to-file, following Claude Code's pattern: about 25k tokens, or 50k characters, then a file path [28].
- Add per-server `enabled_tools` and `disabled_tools`, and per-server startup and call timeouts.
- Pin tool definitions by hash with re-approval (section 2.5).
- Cancel on Esc.
- Restart crashed servers.
- Handle `list_changed` by re-listing and re-pinning.

**Next:**

- Elicitation in form mode as a terminal prompt (`elicitation_callback`).
- Deferred tool loading or tool search once a user has more than a few dozen MCP tools.
- Streamable HTTP with OAuth (CIMD), only if remote servers become a goal.

**Skip:** sampling, roots and logging (deprecated), the tasks extension, and the HTTP+SSE transport.

---

## 3. LiteLLM and reasoning output

### 3.1 LiteLLM versions, security and SDK-relevant changes

**Versions.** The latest stable is **1.114.2 (2026-12-19)**. Its `requires_python` is `<3.16,>=3.10`, with Python-3.14-specific floors of `pydantic>=2.12` and `tiktoken>=0.12` [43][44]. Pre-releases 1.115.0rc2 and 1.116.0.dev1 exist and should be avoided. Patch releases of older minor lines are still being published, and new minor lines arrive about weekly [43][48]. From 1.84.0 onward, versions use bare PEP 440 numbers, so pins must drop the old `-stable` suffix [50].

**Security.**

- **1.82.7 and 1.82.8 (2026-03-24).** These were live for about 40 minutes and dropped a `litellm_init.pth` file. Versions up to 1.82.6 were audited, and 1.83.0 came from a new pipeline [47].
- **1.107.0 (2026-10-21).** All seven wheels were live from 11:39:51 to 13:23 UTC. They "contained compiled malware which steals credentials and loads remote-code execution tools" [45]. The root cause was an admin key committed to a public repository in May 2026 and never revoked [46].
- **Other CVEs found are proxy-side,** for example CVE-2026-42208, fixed in 1.83.7. None affected the SDK paths termcoder uses.

**Recommended constraint:** `litellm>=1.114.2,!=1.107.0,<2`, with an exact, hash-locked pin to the tested version. Waiting a few days before adopting a new release is a cheap defence, because both compromises were caught within hours.

**SDK-level changes between 1.84 and 1.114 that touch termcoder's usage** [49]–[58]:

- **Streaming and cost:**
  - `stream_chunk_builder` now carries response cost through (1.100).
  - The final streamed usage object gains a `cost` field (1.101).
  - Streamed `response_cost` reporting 0.0 is fixed (1.114).
  - `CustomStreamWrapper.close()` releases the connection (1.108).
  - Streamed tool-call arguments are assembled in linear time (1.97).
  - Tool calls that arrive only in done events are fixed (1.112).
- **Ollama:**
  - `tool_calls` and `tool_call_id` are forwarded, fixing an infinite tool loop (1.84).
  - `ollama_chat` sets `finish_reason: tool_calls` (1.101).
  - Non-streaming responses read the `thinking` field (1.104).
  - Model-info lookups honour `api_base` (1.113).
  - Replaying tool calls with glued JSON arguments works again (1.114).
- **Reasoning:**
  - The thinking budget from `reasoning_effort` is capped below `max_tokens` (1.100).
  - Legacy Anthropic `budget_tokens` is upgraded to adaptive thinking (1.101).
  - Streamed `thinking_blocks` gain an `index` (1.108).
  - `reasoning_effort: "none"` disables thinking on Claude 5 models (1.110, 1.114).
  - **Breaking (1.114):** adaptive thinking with no effort now defaults to `high` and bills more output.
- **Sampling parameters:**
  - `temperature` and `top_p` are no longer sent to gpt-5.5/5.6 reasoning models (1.100).
  - LiteLLM stopped adding `temperature: 1.0` to Gemini 3+ requests (1.108).
  - It lists `temperature` only for Anthropic models that accept it (1.110).
- **Cost map and model info:**
  - `litellm.get_model_info("openrouter/...")` now raises (1.108).
  - Retired rows were removed (1.104, 1.110).
  - `prompt_token_calculator` was removed in favour of `token_counter` (1.100).
- **Imports:**
  - Faster `import litellm` (1.106, 1.113).
  - httpx log suppression on import was removed, so logs may get noisier (1.114).
- **Search:** `litellm.search(query, search_provider, max_results=10, ...)` still exists, and `searxng` is still a provider, configured with `SEARXNG_API_BASE` [59].
- **python-dateutil:** it is not a declared dependency of 1.114.2 [44]. In 1.83.7, `litellm/llms/brave/search/transformation.py` does `from dateutil import parser` (verified in the installed package), so termcoder's explicit dependency is still justified. It uses `parser`, not the stricter `isoparse`, so dateutil 4.x should be fine. That is an inference; test it.

**Responses API.** LiteLLM bridges in both directions between `/responses` and `/chat/completions` [60]. `ollama_chat` stays on Ollama's native `/api/chat`. Moving would mean replacing `stream_chunk_builder` and all message and tool handling, for benefits that apply only to optional OpenAI models. **Recommendation: stay on chat completions.**

### 3.2 Why `/thinking` shows nothing for local models

These facts are verified:

1. Installed LiteLLM 1.83.7 `ollama_chat` streaming does this: `if chunk["message"].get("thinking") is not None: reasoning_content = ...`. It also moves inline `<think>...</think>` content into `reasoning_content`. It sends `think` only when `reasoning_effort` is given, as a bool, or as the string for model names starting with `gpt-oss` (local file, lines 187–191 and 500–535).
2. termcoder reads `delta.reasoning_content` (`providers/llm_client.py:_chunk_thinking`). The renderer prints it whenever the toggle is on (`ui/renderer.py:stream_thinking`).
3. Ollama: "`default` is used when `think` is not set". Chat returns `message.thinking` [63]. The server source sets `think=true` when it is omitted for models with the thinking capability [66].
4. Devstral, Devstral Small 2, Qwen3-Coder and llama3.1 have no "thinking" tag on ollama.com [69][70][71]. Thinking-capable options include `qwen3`, `qwen3.8` (27b, 256K context), `gpt-oss` (20b/120b, levels low/medium/high) and `flint-1.1` [72][73][74][75].

**Conclusion (inference).** The pipeline already works for thinking models on `ollama_chat/`. The symptom is expected for the models termcoder's users typically run. The remaining real gaps are four:

- There is no capability detection, so the UI cannot say "this model does not reason".
- The `openai/` route against Ollama's `/v1` returns the field as `reasoning`, not `reasoning_content` [64][65], and LiteLLM was not found to rename it.
- Claude 5.x returns blank thinking unless asked (see below).
- Gemini thought summaries require LiteLLM 1.107.0 or later to appear by default [92].

A quick confirmation is `curl localhost:11434/api/show -d '{"model":"<name>"}'` and checking `capabilities`.

### 3.3 Per-provider table: how thinking is surfaced and what termcoder must do

| Path | How to request it | Raw provider field | What termcoder sees via LiteLLM | termcoder action |
|---|---|---|---|---|
| `ollama_chat/` (native `/api/chat`) | Omit `think` (model default, on for thinking models), or `reasoning_effort` maps to `think` (bool; string levels for gpt-oss) [62][63] | `message.thinking` | `delta.reasoning_content` (verified in 1.83.7) | Check `/api/show` capabilities for "thinking" and show "model does not reason" otherwise. Since Ollama v0.40.17, `think:false` means the lowest level for models that cannot disable thinking [67] |
| Ollama `/v1` via `openai/` | `reasoning_effort` or `reasoning.effort`; `none` gives false [64][65] | `delta.reasoning` / `message.reasoning` | Not mapped to `reasoning_content` in the code read | Also read `delta.reasoning`, and prefer `ollama_chat/` |
| llama.cpp server | `--reasoning-format deepseek` (or `auto`); `--reasoning on/off`; `--reasoning-preserve` is on by default [76] | `reasoning_content` (or inline `<think>` with `none`/`deepseek-legacy`) | `reasoning_content` | Keep the inline-tag parser |
| vLLM | `--reasoning-parser <name>`; some models need `chat_template_kwargs` [77] | `reasoning` ("directly replace `reasoning_content` with `reasoning`") | Not confirmed | Read `reasoning` too |
| LM Studio | Separate reasoning field since 0.3.9 (current field name unverified) | `reasoning_content` or `reasoning` | Not confirmed | Read both |
| OpenRouter | `reasoning: {effort|max_tokens|exclude}` [78] | `reasoning` and `reasoning_details` | Mapped to `reasoning_content` per LiteLLM docs [61] | Pass `reasoning_details` back unmodified in tool turns [78] |
| Anthropic Claude 5.x | Adaptive thinking is always on; default effort on Opus 5.5 is `medium`; default `display` is `omitted`, which returns empty thinking [85]. LiteLLM sets `display="summarized"` on its `reasoning_effort` path (main-branch source; inference) | `thinking` blocks with `signature` | `reasoning_content` plus `thinking_blocks` | Send `reasoning_effort` to see thinking. Never send `temperature` (section 5.2) |
| Gemini 3+/4 | `reasoning_effort` maps to `thinking_level`; LiteLLM 1.107.0+ returns thought summaries by default [92] | Thought summary | `reasoning_content` | Upgrade LiteLLM; no `include_thoughts` needed after 1.107 |
| DeepSeek API | Thinking mode | `reasoning_content` | `reasoning_content` | Must pass it back in tool turns [82] |

Not verified: OpenAI GPT-6.x reasoning text over chat completions, and LiteLLM's `ollama/` generate provider.

**Inline markers.** Parse them for robustness, since servers usually parse them already:

- `<think>...</think>`: Qwen3 and DeepSeek-R1 [80].
- `[THINK]...[/THINK]`: Magistral special tokens [79], and possibly some Devstral 2 templates (llama.cpp issue, unverified).
- Harmony `<|channel|>analysis`: gpt-oss. Ollama parses it server-side when the template matches [66]. Leaks were reported only anecdotally, by third-party clients.

LiteLLM `ollama_chat` handles only `<think>`. **Recommendation:**

- Extend `ThinkingFilter` to `<thinking>`, `<reasoning>` and `[THINK]`.
- Read `reasoning_content`, then `reasoning`, then `thinking` from each delta.
- Strip stray `<|channel|>`, `<|message|>` and `<|end|>` tokens from content.

### 3.4 Should reasoning be passed back?

termcoder strips reasoning before storing a message, which breaks or degrades several providers:

- **Anthropic:** "when you return a tool result, echo the assistant message exactly as received. Dropping its thinking blocks loses the reasoning in them" [81]. LiteLLM's docs say a missing `thinking_blocks` can cause a 400 unless `modify_params=True` [61].
- **DeepSeek thinking mode with tools:** "the `reasoning_content` must be fully passed back"; otherwise the request gets a 400 [82].
- **OpenRouter:** pass back `reasoning` or `reasoning_details` unmodified [78].
- **Qwen3:** history "should only include the final output part" [80]. LiteLLM `ollama_chat` already forwards `reasoning_content` on assistant messages as Ollama `thinking` [62], and the model's chat template decides what to keep.

**Recommendation:**

- Keep `reasoning_content` and `thinking_blocks` on assistant messages for the duration of a turn's tool loop, since that is what the providers require.
- Drop them from completed older turns and during compaction.
- Never mix inline `<think>` text back into `content`.

---

## 4. Harness practice, June to December 2026

### 4.1 What changed or became standard

**Context engineering**

- Anthropic's API has server-side compaction in three modes (on demand keeping recent turns verbatim, threshold-triggered, and custom summarizer). It can run in the background, under beta header `compact-2026-09-04` [97]. Anthropic now calls compaction "the primary strategy". Rule-based tool-result clearing (`clear_tool_uses_20250919`) remains, with defaults of a 100k trigger and keeping 3 tool uses [96].
- Claude Code re-injects project instructions, memory, skill descriptions and plan files from disk after compaction. Recently edited files come back only as paths [95].
- Codex (v0.179.0, 2026-12-17) and OpenCode (v2.6.0, 2026-12-17) both tuned asynchronous compaction in December [98][99].
- Anthropic's engineering write-up argues that discarded context must stay recoverable from an append-only log [105]. termcoder's JSONL sessions already fit this.
- No 2026 evidence was found of other major harnesses adopting a PageRank repo map. Aider remains the main user. This is an absence of evidence, not proof.

**Loop design**

- Claude Code sub-agents became background-by-default (week 27, 2026), could nest (week 24) and fork the conversation (week 33) [94]. OpenCode allowed nested sub-agents by default in December [99].
- Steering became explicit. Codex: "`Tab` to steer the current turn" with held queued prompts (v0.178.0, 2026-12-15) [98]. OpenCode has "queued and steered prompts" (v2.5.1) [99].
- Plan mode persists. Claude Code reloads the plan file after compaction [95], and Gemini CLI added autonomous plan execution (v0.63.0) [100].
- Goal loops appeared in both Claude Code and Codex (`/goal`) [94][98].
- Claude Code keeps background commands alive across compaction [95].
- Pi deliberately ships without sub-agents, plan mode, todos or MCP, but with message queuing [104]. It is the counter-example that a small harness can be effective without these.

**Edit formats**

- Hashline, which anchors each line with a 2–3 character content hash, beat apply_patch in 14 of 16 models in its author's own benchmark. The gains were large for weak models, for example Devstral Medium +40.5 points [102].
- A small independent replication found "The gap between models... exceeds the gap between formats". It also found that the fuzzy-matching cascade "fired zero times". Failures came from line numbers pasted into `old_string` and from hallucinated content [103].
- Inference: keep exact string replacement. Invest in error messages that show the actual surrounding text and reject line-number prefixes. Offer `apply_patch` only for GPT and gpt-oss models, which are trained on it.

**Permissions and sandboxing**

- Claude Code's modes are default, acceptEdits, plan, auto, dontAsk and bypassPermissions. Auto mode, where a classifier reviews actions, became the interactive default in v2.1.283 [109].
- Claude Code's sandbox (bubblewrap or Seatbelt with a domain-allowlist proxy) is opt-in. It is not supported on native Windows, and Anthropic states: "Bash sandboxing isn't a security boundary" [110].
- Codex uses `bwrap` + seccomp on Linux and a native Windows sandbox, with `--yolo` as the warned escape hatch [112].
- Cursor uses Landlock + seccomp on Linux and WSL2 on Windows [113].
- OpenCode has no sandbox [114].
- Anthropic's `sandbox-runtime` (beta) adds an alpha native Windows mode [111].
- termcoder's per-action approval plus a no-network Podman container is stricter than most defaults. The host fallback should be as loud as Claude Code's "unsandboxed" prompt title (recommendation).

**Command-output observability**

- Claude Code sends up to about 30,000 characters inline. Beyond that it sends a file path plus a 2,000-character preview. On failure it sends a head-and-tail excerpt of up to about 10,000 characters. `BASH_MAX_OUTPUT_LENGTH` adjusts the limit, and `Ctrl+o` expands output [115].
- Gemini CLI truncates at 40,000 characters, configurable [116].

**Standards**

- AGENTS.md, MCP and goose launched the Linux Foundation's Agentic AI Foundation in December 2025. Agent Skills was added on 2026-10-22 and donated by Anthropic [106][107]. The SKILL.md format was reported unchanged.
- ACP (Agent Client Protocol) has a registry live since 2026-01-28 listing Claude Code, Codex, Gemini CLI, OpenCode and others [108].
- Hooks in Claude Code now span 35 events [101]. Codex and Gemini CLI also ship hooks [98][100].
- No coding CLI implements A2A.

**Local models**

- Ollama's tiered default context makes explicit `num_ctx` mandatory [68].
- Ollama reliably parses tool calls only for models with the tools capability. Several open issues show tool calls returned as JSON text in `content`, so client-side repair is still needed (from issue reports; not individually verified).
- Ollama `format` takes a JSON schema for structured output [117].

### 4.2 Gemini CLI and Cursor status notes

- Gemini CLI's docs carry the banner "Unpaid tier and Google One users: Gemini CLI was replaced by Antigravity CLI on June 18th, 2026". The project still ships, with v0.74.0 on 2026-12-15 [100].
- Cursor's docs URLs now redirect to `docs.grok.com` ("Grok Build"). The research did not establish the background, so treat older Cursor citations as possibly stale.

### 4.3 Ranked missing features for termcoder

These are my judgment, limited to high-value gaps for a small local-first harness.

1. **Esc to interrupt, plus queued input (medium).**
   - Slow local inference makes a 25-step turn long, and today the user cannot stop a wrong direction without killing the process.
   - Every major harness now supports interruption, and Codex and OpenCode added explicit steering and queueing in December [98][99]. Pi ships queuing even as a minimalist [104].
   - Implement cancellation of the in-flight stream and of running commands and MCP calls (MCP `notifications/cancelled` [3]).
   - Queue typed messages and inject them at the next step boundary.
2. **Local-model reliability layer: capability detection plus tool-call repair (small).**
   - Call `/api/show` once per model and cache `capabilities` (tools, thinking, vision) and the context length.
   - Use them to warn when a model lacks tools, to label the thinking display, and to set `num_ctx`.
   - When `tool_calls` is empty but `content` parses as a call to a known tool, validate it against the schema, execute it and log a repair.
   - This directly addresses the `/thinking` confusion and the most common local failure mode [63][68].
3. **Output budgets with spill-to-file (small).**
   - Apply one policy to `run_command` and MCP results: a head-and-tail excerpt with a separate, smaller failure budget, and the full output saved under the session directory with the path given to the model.
   - Use the same truncation for terminal display, with an expand key.
   - Claude Code and Gemini CLI both document this [28][115][116]. It is the cheapest protection for a 4k–32k local context window.
4. **Context hygiene for small windows (small to medium).**
   - Clear old tool results while keeping the last N and never clearing errors (following Anthropic's clear-tool-uses defaults [96]).
   - Add `/compact <focus>`.
   - Re-inject TERMCODER.md/AGENTS.md and the active plan after compaction, as Claude Code does [95].
   - Lower the compaction trigger when `num_ctx` is small.
5. **Todo tool and plan mode (small to medium).**
   - Plan mode is a tool-permission filter (read-only tools) plus a plan file that survives compaction [95].
   - A todo tool gives weaker models explicit state. The benefit for local models is my inference, not measured.
6. **One read-only research sub-agent (medium to large).**
   - Its value is context isolation, not speed: large reads stay out of the main window [94].
   - With slow local inference, start with one synchronous, read-only sub-agent that returns a summary. Skip background and nested agents.
7. **Parallel read-only tool calls (small to medium).**
   - Ollama supports parallel tool calls [117], and Claude Code runs read-only calls in parallel [28].
   - Execute read-only built-ins concurrently and keep approval-gated tools sequential.

Deferred, not recommended for this pass:

- Hooks: useful, but a large surface. Do them after the above.
- ACP server mode: valuable only if editor integration becomes a goal.
- Hashline or alternative edit formats: test on your own local models first.
- A2A and plugin marketplaces.

---

## 5. Dependencies

### 5.1 Dependency table

Versions and dates were verified on PyPI or the project's release pages unless noted. "3.14" refers to the declared Python support.

| Package | Installed | Latest stable (date) | 3.14 | Recommended constraint | Breaking changes that touch termcoder |
|---|---|---|---|---|---|
| litellm | 1.83.7 | 1.114.2 (2026-12-19) [43] | requires `<3.16,>=3.10` | `>=1.114.2,!=1.107.0,<2` plus lockfile | Section 3.1. Avoid 1.82.7, 1.82.8 and 1.107.0 |
| mcp | 1.27.2 | 2.4.0 (2026-12-18); 1.x latest 1.30.0 (2026-09-07) [14] | `>=3.11` | `>=2.4,<3` | Section 2.3. 2.3.0+ pulls in `httpx2` |
| pydantic | 2.12.5 | 2.14.4 (2026-11-19, changelog date) [118] | Yes | `>=2.12,<3` | 2.14.2: JSON validation now applies `extra` handling like Python validation; 2.13: `PydanticUserError` is a `RuntimeError` |
| prompt_toolkit | 3.0.52 | 3.0.53 (2026-07-26) [119] | `>=3.10` | `>=3.0.52,<4` | No deprecations listed |
| rich | 15.0.0 | 15.0.0 (2026-04-12), already latest [120] | Yes | `>=15,<16` | None. Unreleased notes drop 3.9 |
| typer | 0.26.7 | 0.29.5 (2026-12-18) [121] | `>=3.11` | `>=0.29.5,<0.30` | 0.29.0 removes `click_type` (termcoder does not use it, checked by grep) and makes pydantic a dependency; 0.27.0 changes metavar printing in help |
| tree-sitter | 0.25.2 | 0.27.0 (2026-11-23) [126][127] | `>=3.11` | `>=0.25.2,<0.28` after a smoke test | 0.26.0 removed `Language.query()`, `Language.version`, and the `timeout_micros` attributes. `repomap/tags.py` tries `Query(lang, src)` first and falls back to `lang.query()` only on ImportError, so it is compatible |
| tree-sitter-language-pack | 0.13.0 | 2.2.0 (2026-12-12); **keep 0.13.0** [128] | 0.13.0 has abi3 wheels | `>=0.13.0,<1` | 1.x and 2.x download on first use: "On first use, the matching platform bundle downloads" [129]. 0.13.0 declares `tree-sitter>=0.25.2` with no cap, and no breakage reports with 0.26/0.27 were found (untested) |
| python-dateutil | 2.9.0.post0 | 4.0.0 (2026-11-01) [122] | `>=3.11` | `>=2.9.0.post0,<5` | 3.0: tz data no longer bundled, `tzfile` rewritten; 4.0: stricter `isoparse`. LiteLLM uses only `dateutil.parser` |
| pytest (dev) | 9.0.3 | 9.2.0 (2026-10-27) [123] | `>=3.10` | `>=9.0,<10` | 9.2: `Metafunc.parametrize` `indirect`/`ids`/`scope` are keyword-only; several deprecations scheduled for pytest 10 |
| tiktoken (opt.) | 0.12.0 | 0.14.0 (2026-08-17) [138] | cp314 wheels | `>=0.12,<0.15` | None. Downloads BPE files on a cache miss [130]; LiteLLM bundles `cl100k_base` and points `TIKTOKEN_CACHE_DIR` at it [131] |
| lancedb (opt.) | 0.33.0 | 0.42.1 (2026-11-30) [132] | abi3 cp311 wheels; classifiers list only up to 3.13 | `>=0.33,<0.43` after tests | Full 0.34–0.42 notes not reviewed. Run the semantic-search tests |
| pyarrow (opt.) | 24.0.0 | 26.0.1 (2026-11-03) [133] | cp314 wheels | `>=24,<27` | 26.0: NumPy 2 required, Python 3.10 dropped |
| starlette (opt.) | 1.3.1 | 1.11.2 (2026-12-19) [134] | `>=3.11` | `>=1.3.1,<2` | TestClient prefers `httpx2`: "Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead." 1.9: TestClient streams bodies |
| uvicorn (opt.) | 0.49.0 | 0.58.0 (2026-12-16) [137] | `>=3.11` | `>=0.49,<0.59` | 0.55: header values without a colon are a usage error |
| websockets (opt.) | not stated | 17.4 (2026-10-30) [125] | `>=3.11` | `>=16,<18` | termcoder does not import it directly. 17.0 makes some arguments keyword-only; 17.4 caps messages at 4,096 fragments |
| hatchling (build) | not stated | 1.33.0 (2026-10-27/28) [124] | `>=3.10` | `hatchling>=1.28` | None listed |
| httpx2 (new dev dep) | — | 2.18.1 (2026-12-07) [136] | `>=3.11` | `httpx2>=2.10` in dev | A fork of httpx 0.28.1 by Pydantic: "taking over stewardship". Import name is `httpx2`; it uses the OS trust store via `truststore` |

Notes:

- **httpx2.** Starlette added httpx2 support in PR #3291 (merged 2026-05-25). The maintainer's reason: "`httpx` has become somehow unmaintained" [135]. termcoder's `tests/test_remote_server.py` uses `starlette.testclient.TestClient`, so add `httpx2` to the `dev` extra. mcp 2.3.0+ also depends on it [25].
- **Offline.** The offline requirement holds as long as tree-sitter-language-pack stays on 0.13.0, and LiteLLM's bundled tokenizer covers token counting.

### 5.2 Built-in default models

Verified on vendor model and deprecation pages.

| Role | Replace | With (LiteLLM string) | Context / max output | Notes |
|---|---|---|---|---|
| Anthropic | `claude-3-5-sonnet-20241022` (retired 2025-10-28) [87] | `anthropic/claude-sonnet-5-5` | 1M / 128K; $2 / $10 per MTok [86] | Adaptive thinking is always on (default effort `medium` on Opus 5.5, `high` on Sonnet 5.5). Do not send `temperature`. `claude-opus-5-5` ($4 / $20) is Anthropic's suggested starting point for most workloads |
| OpenAI | `gpt-4o` (shutdown 2027-01-14) [89] | `gpt-6.2-sol` | 1.05M context / 128K output; $2 / $10 [88] | Chat completions supported. Rejects `reasoning_effort: none`. Flagship is `gpt-6.3-astra` ($8 / $40) |
| Gemini | (current default not checked) | `gemini/gemini-4-carbon` (stable) or `gemini/gemini-3.8-flash` | 1,048,576 / 65,536 for Carbon [90] | `gemini-2.5-*` shut down 2026-12-01 [91]. Do not send `temperature` to Gemini 3+ (termcoder already handles this) |
| Ollama | `ollama_chat/llama3.1` | `ollama_chat/qwen3-coder:30b` | 256K max (set `num_ctx` to 32–64k) [69] | 19 GB, tools capability, no thinking. For thinking: `qwen3.8:27b` (tools, thinking, vision, 256K) [72], or `gpt-oss:20b` (14 GB, 128K) for GPUs under 24 GB [73] |

**Sampling-parameter fix (necessary).** termcoder's `_deprecates_sampling_params` covers only Gemini 3+. Anthropic: "Models that already accept only the defaults, such as Claude 4.7 and later models", and in `2026-10-21` any `temperature` "returns a 400 error, even at the parameter's default value" [84]. LiteLLM also stopped forwarding `temperature` to OpenAI gpt-5.5+ reasoning models [51]. Extend the check to Claude ≥4.7 and to OpenAI reasoning models, or default `temperature` to unset for every cloud model.

Cost tracking needs these IDs in LiteLLM's cost map. LiteLLM published day-0 posts for Sonnet 5.5 (2026-09-28), Gemini 4 Carbon (2026-11-10) and GPT-6.2 (2026-11-17) [93], so 1.114.x should include them. This was not confirmed by key lookup.

---

## 6. Open questions and limitations

- **The thinking bug was not reproduced live.** The diagnosis rests on the installed LiteLLM source, Ollama docs and source, and library capability tags. Confirm it with `/api/show` on the models the owner actually uses.
- **LiteLLM's `openai/` handling of a `reasoning` delta field** was checked only in part of `streaming_handler.py`. LiteLLM may expose the field via `provider_specific_fields`.
- **MCP SDK on a background-thread loop.** No official guidance exists. The single-owner-task design follows from anyio task-group rules and the SDK source, but has not been tested. Watch Windows stdio hangs [26].
- **`list_changed` from legacy servers via `message_handler`** is inferred from the SDK source and not documented.
- **tree-sitter-language-pack 0.13.0 with tree-sitter 0.27.0** has no reported breakage, but was not tested.
- **LiteLLM release notes for 1.85–1.99 were sampled, not read exhaustively.** Pages longer than 100k characters were read only in part.
- **Some security incident details are secondary.** Claude Code CVE-2026-21852 and the OX "RCE by design" claims come through The Register and CSA, and their dates and scores vary between sources.
- **Host behaviour for Crush, Amp and Goose** (sandboxing, MCP details) was not found in official docs. Cline and Cursor findings rest partly on forum posts.
- **Not verified:**
  - OpenAI GPT-6.x reasoning text over chat completions.
  - Current LM Studio reasoning field name.
  - The exact release dates for OpenAI and Gemini models (vendor pages give none; dates above come from LiteLLM blog posts).
- **Several fetched doc sites (modelcontextprotocol.io, docs.ollama.com) embed front-matter text addressed to AI agents** about their search APIs. It was ignored and does not affect the findings.
- **Currency.** Everything here is current as of 2026-12-20. MCP's next revision is due 2027-03-30, and LiteLLM ships a new minor about weekly.

---

## 7. Sources

1. MCP specification 2026-07-28, Key Changes. modelcontextprotocol.io. https://modelcontextprotocol.io/specification/2026-07-28/changelog
2. MCP 2026-07-28, Versioning. https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning
3. MCP 2026-07-28, stdio transport. https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio
4. MCP 2026-07-28, server/discover. https://modelcontextprotocol.io/specification/2026-07-28/server/discover
5. MCP 2026-07-28, Tools. https://modelcontextprotocol.io/specification/2026-07-28/server/tools
6. MCP 2026-07-28, Multi Round-Trip Requests. https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr
7. MCP 2026-07-28, Elicitation. https://modelcontextprotocol.io/specification/2026-07-28/client/elicitation
8. MCP 2026-07-28, Streamable HTTP. https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http
9. MCP 2026-07-28, Authorization. https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization
10. MCP draft changelog. https://modelcontextprotocol.io/specification/draft/changelog
11. MCP roadmap (updated 2026-11-16). https://modelcontextprotocol.io/development/roadmap
12. MCP blog, release cycle (2026-11-11). https://blog.modelcontextprotocol.io/posts/mcp-release-cycle/
13. MCP blog, 2026-07-28 release. https://blog.modelcontextprotocol.io/posts/2026-07-28/
14. PyPI, mcp. https://pypi.org/project/mcp/
15. MCP Python SDK, Migration Guide v1 to v2. https://py.sdk.modelcontextprotocol.io/migration/index.md
16. MCP Python SDK, What's new in v2. https://py.sdk.modelcontextprotocol.io/whats-new/
17. MCP Python SDK, Client. https://py.sdk.modelcontextprotocol.io/client/
18. MCP Python SDK, Client transports. https://py.sdk.modelcontextprotocol.io/client/transports/
19. MCP Python SDK, Subscriptions. https://py.sdk.modelcontextprotocol.io/client/subscriptions/
20. MCP Python SDK, Protocol versions. https://py.sdk.modelcontextprotocol.io/protocol-versions/
21. python-sdk source, client.py at v2.4.0 (with session.py, types). https://raw.githubusercontent.com/modelcontextprotocol/python-sdk/v2.4.0/src/mcp/client/client.py
22. python-sdk source, stdio.py at v2.4.0. https://raw.githubusercontent.com/modelcontextprotocol/python-sdk/v2.4.0/src/mcp/client/stdio.py
23. python-sdk v1.x README. https://raw.githubusercontent.com/modelcontextprotocol/python-sdk/v1.x/README.md
24. MCP blog, SDK betas for 2026-07-28. https://blog.modelcontextprotocol.io/posts/sdk-betas-2026-07-28/
25. python-sdk GitHub releases. https://github.com/modelcontextprotocol/python-sdk/releases
26. python-sdk issue #3804 (stdio hang, Windows, CPython 3.14). https://github.com/modelcontextprotocol/python-sdk/issues/3804
27. langchain-mcp-adapters issue #578. https://github.com/langchain-ai/langchain-mcp-adapters/issues/578
28. Claude Code docs, MCP. https://code.claude.com/docs/en/mcp
29. Codex docs, MCP (CLI). https://learn.chatgpt.com/docs/extend/mcp?surface=cli
30. Gemini CLI docs, MCP servers. https://geminicli.com/docs/tools/mcp-server/
31. OpenCode docs, MCP servers. https://opencode.ai/docs/mcp-servers/
32. Cline docs, MCP overview. https://docs.cline.bot/mcp/mcp-overview
33. Cursor forum, CLI declines form elicitation (2026-11). https://forum.cursor.com/t/cursor-agent-declares-mcp-form-elicitation-but-declines-every-elicitation-create-without-showing-it/177509
34. Anthropic Engineering, Code execution with MCP (2025-11-04). https://www.anthropic.com/engineering/code-execution-with-mcp
35. Anthropic Engineering, Advanced tool use (2025-11-24). https://www.anthropic.com/engineering/advanced-tool-use
36. Cloudflare, Code Mode (2025-09-26). https://blog.cloudflare.com/code-mode/
37. MCP Security Best Practices (latest). https://modelcontextprotocol.io/specification/latest/basic/security_best_practices
38. OWASP MCP Security Cheat Sheet. https://cheatsheetseries.owasp.org/cheatsheets/MCP_Security_Cheat_Sheet.html
39. Simon Willison, The lethal trifecta (2025-06-16). https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
40. Check Point Research, Cursor MCPoison (2025). https://research.checkpoint.com/2025/cursor-vulnerability-mcpoison/
41. The Register, Claude Code trust prompt one-click RCE (2026-05-07). https://theregister.com/security/2026/05/07/claude-code-trust-prompt-can-trigger-one-click-rce/5235319
42. Cloud Security Alliance, research note on OX Security MCP by-design RCE (2026-04-20). https://labs.cloudsecurityalliance.org/research/csa-research-note-mcp-by-design-rce-ox-security-20260420/
43. PyPI, litellm release history. https://pypi.org/project/litellm/#history
44. PyPI JSON, litellm 1.114.2. https://pypi.org/pypi/litellm/1.114.2/json
45. LiteLLM blog, Security incident Oct 21 2026. https://docs.litellm.ai/blog/security-incident-oct-21-2026
46. LiteLLM blog, Oct 21 attack chain (2026-10-23). https://docs.litellm.ai/blog/security-incident-oct-21-2026-attack-chain
47. LiteLLM blog, Security update March 2026. https://docs.litellm.ai/blog/security-update-march-2026
48. LiteLLM blog, Version support policy. https://docs.litellm.ai/blog/version-support
49. LiteLLM release notes v1.114.0. https://docs.litellm.ai/release_notes/v1.114.0/v1-114-0.md
50. LiteLLM release notes v1.84.0. https://docs.litellm.ai/release_notes/v1.84.0/v1-84-0.md
51. LiteLLM release notes v1.100.0. https://docs.litellm.ai/release_notes/v1.100.0/v1-100-0.md
52. LiteLLM release notes v1.101.0. https://docs.litellm.ai/release_notes/v1.101.0/v1-101-0.md
53. LiteLLM release notes v1.104.0. https://docs.litellm.ai/release_notes/v1.104.0/v1-104-0.md
54. LiteLLM release notes v1.106.0. https://docs.litellm.ai/release_notes/v1.106.0/v1-106-0.md
55. LiteLLM release notes v1.108.0. https://docs.litellm.ai/release_notes/v1.108.0/v1-108-0.md
56. LiteLLM release notes v1.110.0. https://docs.litellm.ai/release_notes/v1.110.0/v1-110-0.md
57. LiteLLM release notes v1.112.0. https://docs.litellm.ai/release_notes/v1.112.0/v1-112-0.md
58. LiteLLM release notes v1.113.0. https://docs.litellm.ai/release_notes/v1.113.0/v1-113-0.md
59. LiteLLM docs, Search. https://docs.litellm.ai/docs/search
60. LiteLLM docs, Responses API. https://docs.litellm.ai/docs/response_api
61. LiteLLM docs, Reasoning content. https://docs.litellm.ai/docs/reasoning_content
62. LiteLLM source, ollama chat transformation (main). https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/llms/ollama/chat/transformation.py
63. Ollama docs, Thinking. https://docs.ollama.com/capabilities/thinking
64. Ollama docs, OpenAI chat completions. https://docs.ollama.com/api/openai-chat-completions.md
65. Ollama source, openai/openai.go (main). https://raw.githubusercontent.com/ollama/ollama/main/openai/openai.go
66. Ollama source, server/routes.go (main). https://raw.githubusercontent.com/ollama/ollama/main/server/routes.go
67. Ollama GitHub releases. https://github.com/ollama/ollama/releases
68. Ollama docs, Context length. https://docs.ollama.com/context-length
69. Ollama library, qwen3-coder. https://ollama.com/library/qwen3-coder
70. Ollama library, devstral. https://ollama.com/library/devstral
71. Ollama library, devstral-small-2. https://ollama.com/library/devstral-small-2
72. Ollama library, qwen3.8. https://ollama.com/library/qwen3.8
73. Ollama library, gpt-oss. https://ollama.com/library/gpt-oss
74. Ollama library, flint-1.1. https://ollama.com/library/flint-1.1
75. Ollama library, thinking models. https://ollama.com/search?c=thinking
76. llama.cpp server README. https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md
77. vLLM docs, Reasoning outputs. https://docs.vllm.ai/en/latest/features/reasoning_outputs/
78. OpenRouter docs, Reasoning tokens. https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
79. Hugging Face, Magistral-Small-2509 model card. https://huggingface.co/mistralai/Magistral-Small-2509
80. Hugging Face, Qwen3-30B-A3B model card. https://huggingface.co/Qwen/Qwen3-30B-A3B
81. Claude docs, Thinking with tool workflows. https://platform.claude.com/docs/en/build-with-claude/thinking-tool-workflows
82. DeepSeek API docs, Thinking mode. https://api-docs.deepseek.com/guides/thinking_mode
83. Claude docs, API versions. https://platform.claude.com/docs/en/api/versioning
84. Claude docs, Migrating to API version 2026-10-21. https://platform.claude.com/docs/en/api/migration-2026-10-21
85. Claude docs, What's new in Opus 5.5. https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5
86. Claude docs, Models overview. https://platform.claude.com/docs/en/models/overview
87. Claude docs, Model deprecations. https://platform.claude.com/docs/en/about-claude/model-deprecations
88. OpenAI docs, Models and gpt-6.2-sol. https://developers.openai.com/api/docs/models and https://developers.openai.com/api/docs/models/gpt-6.2-sol
89. OpenAI docs, Deprecations. https://developers.openai.com/api/docs/deprecations
90. Google AI Studio docs, Models and gemini-4-carbon. https://aistudio.google.com/docs/models and https://aistudio.google.com/docs/models/gemini-4-carbon
91. Google AI Studio docs, Deprecations. https://aistudio.google.com/docs/deprecations
92. LiteLLM docs, Gemini provider. https://docs.litellm.ai/docs/providers/gemini
93. LiteLLM blog archive. https://docs.litellm.ai/blog/archive
94. Claude Code docs, What's new. https://code.claude.com/docs/en/whats-new
95. Claude Code docs, Context window. https://code.claude.com/docs/en/context-window
96. Claude docs, Context editing. https://platform.claude.com/docs/en/build-with-claude/context-editing
97. Claude docs, Compaction. https://platform.claude.com/docs/en/build-with-claude/compaction
98. Codex changelog. https://learn.chatgpt.com/docs/changelog
99. OpenCode changelog. https://opencode.ai/changelog
100. Gemini CLI changelogs. https://geminicli.com/docs/changelogs/
101. Claude Code docs, Hooks. https://code.claude.com/docs/en/hooks
102. Can Bölük, The Harness Problem (2026-02-12). https://stencil.so/blog/the-harness-problem
103. nwyin, Hashline vs replace: does the edit format matter? https://dev.to/nwyin/hashline-vs-replace-does-the-edit-format-matter-15n2
104. Mario Zechner, pi coding agent (2025-11-30). https://www.mariozechner.at/posts/2025-11-30-pi-coding-agent/
105. Anthropic Engineering, Scaling Managed Agents (2026-04-08). https://www.anthropic.com/engineering/managed-agents
106. Anthropic, Donating Agent Skills to the Agentic AI Foundation (2026-10-22). https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation
107. Linux Foundation, AAIF announces four new projects (2026-10-22). https://www.linuxfoundation.org/press/agentic-ai-foundation-announces-four-new-projects-agent-skills-open-responses-openenv-and-opensandbox
108. Zed blog, ACP Registry (2026-01-28). https://zed.dev/blog/acp-registry
109. Claude Code docs, Permission modes. https://code.claude.com/docs/en/permission-modes
110. Claude Code docs, Sandboxing. https://code.claude.com/docs/en/sandboxing
111. sandbox-runtime GitHub repository. https://github.com/anthropic-experimental/sandbox-runtime
112. Codex docs, Agent approvals and security. https://learn.chatgpt.com/docs/agent-approvals-security
113. Cursor blog, Agent sandboxing (2026-02-18). https://cursor.com/blog/agent-sandboxing
114. OpenCode docs, Permissions. https://opencode.ai/docs/permissions/
115. Claude Code docs, Tools reference: output limits. https://code.claude.com/docs/en/tools-reference#output-limits
116. Gemini CLI docs, Configuration. https://geminicli.com/docs/reference/configuration/
117. Ollama docs, Tool calling and Structured outputs. https://docs.ollama.com/capabilities/tool-calling and https://docs.ollama.com/capabilities/structured-outputs
118. Pydantic changelog. https://pydantic.dev/docs/validation/latest/get-started/changelog/
119. PyPI prompt-toolkit and CHANGELOG. https://pypi.org/project/prompt-toolkit/ and https://raw.githubusercontent.com/prompt-toolkit/python-prompt-toolkit/main/CHANGELOG
120. PyPI rich and CHANGELOG. https://pypi.org/project/rich/ and https://raw.githubusercontent.com/Textualize/rich/master/CHANGELOG.md
121. Typer release notes and PyPI. https://typer.tiangolo.com/release-notes/ and https://pypi.org/project/typer/
122. python-dateutil NEWS and PyPI JSON. https://raw.githubusercontent.com/dateutil/dateutil/master/NEWS and https://pypi.org/pypi/python-dateutil/json
123. pytest changelog. https://docs.pytest.org/en/stable/changelog.html
124. Hatchling history and PyPI. https://hatch.pypa.io/latest/history/hatchling/ and https://pypi.org/project/hatchling/
125. websockets changelog. https://websockets.readthedocs.io/en/stable/project/changelog.html
126. py-tree-sitter releases. https://github.com/tree-sitter/py-tree-sitter/releases
127. PyPI tree-sitter. https://pypi.org/project/tree-sitter/#history
128. PyPI tree-sitter-language-pack (history and 0.13.0 JSON). https://pypi.org/project/tree-sitter-language-pack/#history and https://pypi.org/pypi/tree-sitter-language-pack/0.13.0/json
129. tree-sitter-language-pack docs, Download model. https://docs.tree-sitter-language-pack.xberg.io/concepts/download-model/
130. tiktoken source, load.py. https://raw.githubusercontent.com/openai/tiktoken/main/tiktoken/load.py
131. LiteLLM source, default_encoding.py. https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/litellm_core_utils/default_encoding.py
132. PyPI lancedb. https://pypi.org/project/lancedb/#history
133. PyPI pyarrow and Apache Arrow 26.0.0 release notes. https://pypi.org/project/pyarrow/#history and https://arrow.apache.org/release/26.0.0.html
134. Starlette releases and testclient.py source. https://github.com/Kludex/starlette/releases and https://raw.githubusercontent.com/Kludex/starlette/main/starlette/testclient.py
135. Starlette PR #3291, Support httpx2 in the test client. https://github.com/Kludex/starlette/pull/3291
136. httpx2 on PyPI and migration guide. https://pypi.org/project/httpx2/ and https://pydantic.dev/docs/httpx2/get-started/migration/
137. uvicorn releases and PyPI. https://github.com/Kludex/uvicorn/releases and https://pypi.org/project/uvicorn/#history
138. PyPI tiktoken. https://pypi.org/project/tiktoken/#history
