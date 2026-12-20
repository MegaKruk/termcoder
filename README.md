# termcoder

A privacy-first, terminal-native agentic coding assistant. It is an interactive
chat REPL with a single agent loop, a small set of file and shell tools, strict
workspace confinement, diff-based approval for every change, per-chat history
stored as plain text, a sandbox for shell commands, automatic conversation
compaction, and undo for file edits.

termcoder is built to run fully locally against an Ollama model so no code or
prompt leaves your machine. Cloud models are optional and only activate when
you set the matching API key.

## What is included

Core assistant:

- Interactive REPL built on prompt_toolkit and Rich.
- A single agent loop over LiteLLM that works with local Ollama models and
  cloud models (OpenAI, Anthropic) through one code path.
- Core tools: read_file, list_directory, find_files, search_text (ripgrep
  with a built-in fallback and a per-search include glob), write_file,
  edit_file, and run_command.
- Esc stops a running turn cleanly, and what you type while the agent works is
  queued for afterwards.
- Read-only tool calls of one step run in parallel.
- Context management: long command output saved to files the model can read
  back, clearing of old tool results, and summarizing of older turns.
- An optional task list the agent keeps for multi-step work (`/todo`).
- Workspace confinement: every path is validated and cannot escape the
  workspace directory.
- Approval gate: every file write and shell command shows a diff or the exact
  command and must be approved. You can approve once, approve a tool for the
  whole session, or reject with feedback.
- Per-chat sessions saved as JSON Lines, with resume support.

Safety and context:

- Sandboxed shell execution. By default run_command runs inside an ephemeral,
  rootless Podman container (Docker is a fallback). The container drops all
  capabilities, disables new privileges, has no network unless you opt in, and
  is limited in memory, CPU and process count. The workspace is mounted so
  edits and build output are visible on the host. If no container engine is
  available, commands run on the host and the approval prompt says so.
- Token counting and automatic compaction. As a session approaches the model's
  context window, older turns are summarized and recent turns are kept verbatim.
  The full transcript on disk is never altered; the summary is folded into the
  system prompt at request time. Compact on demand with /compact.
- File snapshots and undo. The file changes from each turn are captured, so
  /undo reverts the most recent turn: prior contents are restored and files the
  agent newly created are removed. Note that run_command effects are not
  snapshotted, since a command can change anything.

Understanding:

- Repository map. A token-budgeted overview of the most important symbols in
  the workspace, built with tree-sitter parsing and PageRank over the file
  reference graph, cached by file mtime, and folded into the system prompt as
  a stable, cacheable block. It is built once per session so the prompt prefix
  stays cache-friendly; /map shows it and /map refresh rebuilds it after big
  changes. Eight languages out of the box: Python, JavaScript, TypeScript,
  Go, Rust, Java, C, and C++; adding one is a single query file.
- Project memory. The first of TERMCODER.md or AGENTS.md found in the
  workspace is loaded into the system prompt as durable project context
  (conventions, commands, architecture notes). It is a plain markdown file
  you own, edit, and commit. Ask the agent to remember something and it
  proposes an edit to that file through the normal diff approval; /memory
  shows what is loaded and /memory reload re-reads it.

Extensibility:

- Skills. Agent-Skills-style SKILL.md folders give the agent reusable,
  project-specific know-how. Progressive disclosure keeps this cheap: only
  each skill's name and one-line description load at startup, the full
  instructions load on demand when the agent calls read_skill, and bundled
  scripts or references are opened with the ordinary file and command tools.
  Drop folders under .termcoder/skills and list them with /skills.
- MCP client. termcoder connects to Model Context Protocol servers running as
  local subprocesses, and every tool they expose becomes available to the
  agent behind the same approval gate as everything else. Tool names are
  namespaced per server so two servers cannot collide. Configure servers under
  mcp_servers; only add servers you trust, since their tools are
  model-controlled.
- Web search. An optional web_search tool reaches the web through LiteLLM's
  unified search API, defaulting to a self-hosted SearXNG instance so queries
  stay private. Results are treated as untrusted input: the tool labels them as
  such, and any action the agent takes on what it reads still passes through
  approval. Off by default; enable it under web_search.
- Semantic code search (optional). When enabled, the workspace is chunked and
  embedded into a local LanceDB index, and a semantic_search tool finds code by
  meaning rather than exact text. Embeddings come from a local Ollama model by
  default, so code never leaves your machine. Agentic grep stays the primary
  tool; this helps on large codebases. Off by default; enable under
  semantic_search and rebuild the index with /index.
- Remote control over the LAN (optional). When enabled, termcoder starts a
  small local web server so a phone on the same network can attach to the
  session: watch output and tool activity stream live, send messages, and
  answer approval prompts from the phone. The terminal stays the source of
  truth; the phone is a thin remote and both drive one shared session. Reasoning
  display is a shared toggle, so /thinking or the phone checkbox streams the
  model's thinking to both at once. Off by default; enable with --remote or
  under remote, and install the extra with pip install -e ".[remote]".

Memory and structure:

- Structured project memory. TERMCODER.md is parsed into sections by its
  markdown headings, so a large memory file stays navigable: /memory shows a
  section outline, /memory <name> shows one section, and the agent is told the
  section names so it adds new notes under the right heading. A flat file with
  no headings keeps working unchanged.
- Automatic secret loading. If the workspace has a .env file, termcoder loads
  it at startup, so API keys do not have to be re-exported in every new
  terminal. Values already set in your shell take precedence, and .env should
  be git-ignored. See .env.example.
- Cross-platform. termcoder detects the OS and shell and adapts: it tells the
  model to use PowerShell syntax on Windows and POSIX shell syntax on Linux and
  macOS, and the host command runner stops processes correctly on each.

Token economy:

- Usage metering. Every model call is counted, including compaction summaries.
  After each turn a dim line shows tokens in and out (plus cache hits), and
  /usage reports session totals with an estimated cost for cloud models. Set
  show_usage = false in the config to hide the per-turn line.
- Prompt-cache friendly by construction. The system prompt is static and the
  conversation is append-only between compactions, so provider prompt caches
  hit naturally. For Anthropic models termcoder adds cache_control breakpoints
  automatically (cached input is billed at roughly a tenth of the normal
  price); OpenAI caches stable prefixes on its own at roughly half price. Per
  model this can be turned off with cache_prompts = false.
- Cheap summaries. Compaction can use a different, cheaper model via
  context.summary_model, since the summary request is the largest single
  prompt termcoder ever sends.
- Retry on malformed output. Small local models occasionally emit broken
  tool-call JSON; termcoder retries the request up to two times instead of
  failing the whole turn.

## Requirements

- Python 3.14 or newer.
- One model backend:
  - Local (default, recommended for privacy): Ollama running with a
    tool-capable model. For example:
    ```
    ollama pull qwen3-coder:30b
    ```
    That is the built-in default and needs roughly 20 GB of memory. On a
    smaller machine pull a smaller model (for example `qwen3:8b` or
    `devstral-small-2`) and name it under `[models.ollama]` in the config. The
    model must support tool calling; termcoder checks this at startup and
    tells you if the model cannot.
  - Cloud (optional): set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or
    `GEMINI_API_KEY` and pick the model with `--model openai`, `anthropic` or
    `gemini`.
- Optional: ripgrep (`rg`) on your PATH for faster search. Without it, a
  built-in Python scanner is used.
- Optional but recommended: a rootless container engine for the command
  sandbox. Rootless Podman is the default; Docker also works. Pull the sandbox
  image once (for example `podman pull python:3.14-slim`) or enable network for
  the engine so it can pull on first use. Without an engine, commands run on the
  host.
- Optional: tiktoken for a closer token estimate used by compaction. Without it,
  a character-based estimate is used. Install with `pip install -e ".[tokenizers]"`.
- The repository map uses tree-sitter with one grammar package per language
  (Python, JavaScript, TypeScript, Go, Rust, Java, C, C++), installed
  automatically with termcoder. Each package carries its compiled parser, so
  nothing is downloaded at runtime. The all-in-one tree-sitter-language-pack
  is avoided on purpose: its current releases fetch parsers from the network
  on first use, which conflicts with offline use and the privacy-first
  principle.
- The MCP client (the `mcp` package) is installed automatically with termcoder.
  Individual MCP servers are separate programs you install yourself, often run
  with `uvx` or `npx`; you only need them if you configure any.
- Optional: web search needs a search provider. The privacy-preserving default
  is a local SearXNG instance (see "Web search with SearXNG" below). Other
  LiteLLM providers (Tavily, Exa, Perplexity, and so on) work too and read
  their API key from the environment.
- Optional: semantic search needs the `semantic` extra (LanceDB) and an
  embedding model. The default is a local Ollama model; pull it once with
  `ollama pull nomic-embed-text`. Install the extra with
  `pip install -e ".[semantic]"`. Without it, semantic search stays off and
  nothing else changes.

## Install

termcoder needs Python 3.14 or newer. The recommended way to install it as a
global command is pipx, which gives it its own isolated environment. The steps
are the same on Linux and Windows 11; only the first one differs.

1. Install pipx, once.

   Linux (use your distribution's package, for example):

   ```
   sudo pacman -S python-pipx        # Arch, Manjaro
   sudo apt install pipx             # Debian, Ubuntu
   pipx ensurepath
   ```

   Windows 11 (PowerShell):

   ```
   py -3.14 -m pip install --user pipx
   py -3.14 -m pipx ensurepath
   ```

   Open a new terminal afterwards so the updated PATH takes effect.

2. Build the package. From the project root:

   ```
   pipx run build
   ```

   This writes `dist/termcoder-0.8.0-py3-none-any.whl`. The wheel is pure
   Python, so one file built on either system installs on both.

3. Install it, with the optional features you want in the brackets:

   ```
   pipx install --python 3.14 "./dist/termcoder-0.8.0-py3-none-any.whl[remote,semantic,tokenizers]"
   ```

   On Windows use `--python 3.14` the same way and a backslash path if you
   prefer: `".\dist\termcoder-0.8.0-py3-none-any.whl[remote]"`. Leave the
   brackets out for the core install. The extras are: `remote` (LAN remote
   control), `semantic` (semantic code search), `tokenizers` (closer token
   estimates).

To upgrade an existing install, add `--force` to the same command. To remove
it: `pipx uninstall termcoder`. Check what is installed with
`termcoder --version`.

If you would rather skip the build step, pipx can install straight from the
project folder: `pipx install --python 3.14 ".[remote]"`.

For development, install in editable mode into a virtual environment instead:

```
pip install -e ".[dev,remote,semantic,tokenizers]"
```

### A note on dependency safety

termcoder depends on LiteLLM, which had malicious releases published to PyPI
in 2026 (1.82.7, 1.82.8 and 1.107.0). termcoder's requirements exclude those
versions. If you want an install that cannot drift to a release you have not
vetted, install with the pinned versions in `constraints.txt`, which records
the exact set the test suite was run against:

```
PIP_CONSTRAINT=constraints.txt pipx install --python 3.14 "./dist/termcoder-0.8.0-py3-none-any.whl[remote]"
```

(PowerShell: `$env:PIP_CONSTRAINT = "constraints.txt"` on the line before.)

## Run

Start a chat in the current directory (this becomes the workspace):

```
termcoder
```

Or point it at a specific workspace and pick a model:

```
termcoder chat --workspace /path/to/project --model anthropic
```

List configured models or past sessions:

```
termcoder models
termcoder sessions
```

You can also run it without installing:

```
python -m termcoder
```

### Windows

termcoder runs on Windows 11 the same way. In PowerShell:

```
termcoder chat --workspace C:\path\to\project --model openai
```

The command sandbox uses a container engine when one is available (Podman
Desktop or Docker Desktop). Sandboxed commands run inside a Linux container
even on Windows, so the model is told to write POSIX shell commands for them.
Without an engine, or after `/sandbox off`, commands run on your machine with
approval for each one, and the model is told to use the syntax of the shell
termcoder was started from (PowerShell or cmd). Set environment
variables for the session with `$env:OPENAI_API_KEY = "sk-..."`, or put them in
a `.env` file in the workspace (see below) so they load automatically.

### Secrets and .env

API keys are read from the environment and never stored in config. To avoid
re-exporting them in every new terminal, put them in a `.env` file in the
workspace root:

```
OPENAI_API_KEY=sk-your-key
SEARXNG_API_BASE=http://localhost:8080
```

termcoder loads this file at startup and sets any variable that is not already
defined, so an explicit export still wins. Keep `.env` out of version control.
See `.env.example` for the format.

### In-chat commands

```
/help                               Show help.
/new                                Start a new chat session.
/sessions                           List chat sessions for this workspace.
/resume <id>                        Resume a previous session by id.
/model [name]                       Show or switch the active model.
/compact [focus]                    Summarize older turns now to free context space.
/usage                              Show token and cost usage for this session.
/map [refresh]                      Show the repository map, or rebuild it from the files.
/memory [reload|section]            Show the project memory file or one section, or reload it.
/skills                             List the loaded skills.
/index                              Rebuild the semantic search index (when enabled).
/undo                               Revert the file changes from the most recent turn.
/thinking                           Toggle live display of the model's reasoning tokens.
/mcp [refresh]                      List MCP servers, or reload their tools and show what changed.
/output [on|off|head N|tail N|all]  Toggle showing command output, or set how much to show.
/sandbox [on|off]                   Show where commands run, or switch the sandbox off and on.
/remote                             Show the remote control status and phone URL.
/todo [task|on|off|clear]           Plan a task with a task list, show the list, or switch the task-list tool.
/context [clearing on|off]          Show how full the context is, or switch clearing of old tool results.
/tools                              List the available tools.
/clear                              Clear the screen.
/exit, /quit                        Leave termcoder.
```

### Stopping a turn and typing ahead

Press Esc while the agent is working to stop the turn. Ctrl-C does the same.
The model's reply is cut off, a running command is killed (in the sandbox, the
container is removed), and you get the prompt back. Everything done up to that
point is kept: file changes stay (use `/undo` to revert them), the part of the
reply that was already written stays in the conversation marked as
interrupted, and the next message continues from there.

You can also type while the agent works. What you type is not shown until the
turn ends, because it would be mixed into the reply:

- finish a line with Enter and it is queued; a note confirms it, and it is sent
  as your next message when the turn ends;
- text without Enter appears in the next prompt for you to finish;
- if you stop the turn with Esc, nothing is sent on its own: queued lines are
  put back into the prompt so you can reconsider them.

While an approval question is open the keyboard belongs to that question as
before. With remote control on, the phone page has a stop button during a turn.
If your terminal misbehaves with this, set `interrupt_keys = false` in the
config; Ctrl-C keeps working.

### Task list

For work with several steps you can have the agent keep a task list. It is off
by default and switched on per session:

- `/todo <task>` switches it on and starts the task with the instruction to
  plan it as a list first and tick the steps off while working;
- `/todo` shows the current list, `/todo clear` empties it;
- `/todo on` and `/todo off` switch the tool without starting anything.

The list is stored with the session, so it is still there after `/resume`, and
it is kept in front of the model when older turns are summarized. Set
`todo_tool = true` in the config to have the tool available in every session.

### Context management

Three things keep long sessions within the model's context window. `/context`
shows the current state.

- **Long output goes to a file.** When the output of a command or an MCP tool
  is too long, the model gets its start and end, and the complete output is
  saved under `.termcoder/outputs/<session>/`. The result tells the model the
  path, and it can read any part back with `read_file`. The path is not lost
  later: when the result is cleared the placeholder names the file, and when
  the turn is summarized the file is listed in the system prompt. Switch off
  with `save_long_outputs = false` under `[context]`. The files are plain text
  and can be deleted when a session is no longer needed.
- **Old tool results are cleared.** Once the context is more than 60% full,
  the results of tool calls in all but the last 3 turns are replaced by a short
  placeholder in what the model is sent. Your messages, the model's replies and
  the tool calls themselves stay, and the session file on disk is not changed.
  Clearing only moves forward when the threshold is passed again, so prompt
  caching keeps working in between. Switch it during a session with
  `/context clearing off` and `/context clearing on`, or set
  `clear_tool_results`, `clear_threshold` and `clear_after_turns` under
  `[context]`.
- **Older turns are summarized** (compaction) at 80%, as before.

When the model asks for several read-only tools in one step (reading files,
searching), they run at the same time, up to `max_parallel_tools` (4 by
default; 1 runs them one after another). Tools that change anything, and
commands, always run one at a time and in order.

### Seeing command output

The model always receives the output of the commands it runs. By default you
only see the outcome, for example `podman exit 0`. To see the output yourself,
switch it on in any of these ways:

- during a session with `/output` (toggles), `/output on` or `/output off`;
- for one run with `termcoder --show-output`;
- permanently with `show = true` under `[command_output]` in the config.

stdout and stderr are printed in separate boxes under the command. Long output
is cut in the middle so it does not flood the terminal: by default the first
1500 and the last 1500 characters of each stream are shown, with a marker
saying how much was left out. Change the limits with `/output head N` and
`/output tail N` (0 drops that end, so `/output head 0` shows only the end of
the output), or remove them with `/output all`. The same settings exist as
`head_chars` and `tail_chars` in the config. When remote control is on, the
phone shows the output whenever the terminal does.

### Running commands without the sandbox

Commands run in the sandbox container by default. Some tasks need the real
machine: a GPU, a local database, tools that are not in the container image,
the network. For those you can switch the sandbox off:

- during a session with `/sandbox off`, and back with `/sandbox on`;
- for one run with `termcoder --no-sandbox`;
- permanently with `backend = "host"` under `[sandbox]` in the config.

This is unsafe by nature, and termcoder says so: a boxed warning is shown
when the mode is switched on and at every start in that mode. Without the
sandbox a command runs with your user account's full access to your files,
network and credentials, nothing confines it to the workspace, and `/undo`
cannot revert it. Review every command, and any script it runs, before
approving. To make that review unavoidable, each command asks for approval
while the sandbox is off: "allow this tool for the session" is not offered for
commands, and an allowance given earlier while sandboxed does not carry over.
Switch back with `/sandbox on` as soon as you no longer need the host.

`/sandbox` with no argument shows where commands currently run. The switch only
works from the terminal; a remote client cannot change it. The same warning
and per-command approval apply when no container engine is installed and
termcoder falls back to the host on its own.

## Configuration

Settings are optional and live in `.termcoder/config.toml` inside the
workspace. Anything you do not set falls back to a sensible default, and the
default model is local Ollama. See `.termcoder/config.example.toml` for the
available keys, including how to define extra models, choose the sandbox
backend and image, allow command network access, tune compaction thresholds,
pick a cheaper summary model, harden the container with a read-only root
filesystem, control prompt caching and the usage readout, size or disable the
repository map, point project memory at different files, enable web search,
add skill directories, connect MCP servers, and turn the run_command tool or
undo off entirely.

API keys are never stored in the config file. The config only names the
environment variable that holds each key.

## Web search with SearXNG

Web search is off by default. The recommended provider is SearXNG, a
self-hostable meta-search engine, so your queries are not sent to a tracking
search service. The quickest way to run one locally is Docker:

```
docker run -d --name searxng -p 8080:8080 searxng/searxng
```

SearXNG must return JSON for the API to work. Enable the JSON format in its
settings, for example by adding this to the instance's `settings.yml` (in the
container, `/etc/searxng/settings.yml`) and restarting:

```
search:
  formats:
    - html
    - json
```

Then enable web search in `.termcoder/config.toml`:

```
[web_search]
enabled = true
provider = "searxng"
api_base = "http://localhost:8080"
```

Alternatively, set the `SEARXNG_API_BASE` environment variable instead of
`api_base`. To use a hosted provider instead of SearXNG, set `provider` to one
LiteLLM supports (such as `tavily`, `exa`, or `perplexity`) and export that
provider's API key; no SearXNG instance is then needed.

## Semantic search

Semantic search is optional and off by default. It lets the agent find code by
meaning ("where do we validate user input") instead of an exact grep term,
which helps on large codebases. Everything runs locally.

Install the extra and pull a local embedding model:

```
pip install -e ".[semantic]"
ollama pull nomic-embed-text
```

Enable it in `.termcoder/config.toml`:

```
[semantic_search]
enabled = true
model = "ollama/nomic-embed-text"
auto_index = true
```

On the next start, termcoder builds the index from the workspace (the first
build can take a moment on a large repo) and adds a `semantic_search` tool.
Rebuild the index at any time with `/index`, for example after large changes.
If LanceDB or the embedding model is unavailable, semantic search reports why
and the rest of termcoder is unaffected.

## MCP servers

termcoder can connect to Model Context Protocol servers to gain extra tools.
It uses the MCP Python SDK 2.x and speaks the current protocol revision
(2026-07-28) as well as the older handshake, so both new and older servers
work. For example, to add the official git and fetch servers (both published
on PyPI and run with uvx, which comes with uv):

```
[[mcp_servers]]
name = "git"
command = "uvx"
args = ["mcp-server-git", "--repository", "."]

[[mcp_servers]]
name = "fetch"
command = "uvx"
args = ["mcp-server-fetch"]
```

A server can also be a remote endpoint reached over Streamable HTTP:

```
[[mcp_servers]]
name = "docs"
url = "https://example.com/mcp"
auth_token_env = "DOCS_MCP_TOKEN"
```

A remote server receives the arguments of every tool call, so prefer local
servers for anything private. The bearer token is read from the environment
variable you name; it is never written to the config.

Each server's tools are namespaced as `mcp_<server>_<tool>`. The command
(`uvx` here, `npx` for Node-based servers) must be installed and on your PATH.
If a server fails to start with a "not found in registry" message, the package
name is wrong or unavailable, not termcoder; check the server's current name on
PyPI or npm. What a local server prints to its error stream goes to
`.termcoder/cache/logs/mcp-<name>.log` rather than into your terminal.

Use `/mcp` to list the connected servers and `/mcp refresh` to reload their
tools (and reconnect a server that dropped).

### MCP safety

MCP servers are the main way untrusted code and text can reach the agent, so
termcoder is deliberately strict about them:

- Starting a server needs your approval. A local server is a program that runs
  on your machine, outside the command sandbox, and the config that names it
  lives in the workspace, which might be a repository you just cloned. The
  first time a server appears, and again whenever its command, arguments,
  environment or address change, termcoder shows exactly what would run and
  asks. Approvals are stored in `~/.termcoder/trusted_mcp_servers.json`, per
  workspace, outside the workspace itself.
- Every tool call needs approval, showing the server, the tool and the exact
  arguments. To let specific tools run without asking, list them under
  `auto_approve` for that server. `trust_read_only = true` does the same for
  every tool the server marks as read-only; that mark is the server's own
  claim, so enable it only for a server you trust.
- `enabled_tools` and `disabled_tools` limit which of a server's tools the
  agent can see at all. Fewer tools also means a smaller prompt.
- Tool definitions are fixed when the session starts. If a server announces
  that its tools changed, termcoder tells you and keeps using the definitions
  you started with until you run `/mcp refresh`, which lists what was added,
  removed or redefined. A redefined tool loses any "allow for the session"
  approval.
- Tool descriptions and a server's usage notes are passed to the model as
  information from that server, with invisible characters removed and their
  length capped. Tool results are labelled as external data.

Only configure servers from sources you trust: these measures reduce the risk
from a misbehaving server but cannot remove it.

## Remote control over the LAN

Remote control is optional and off by default. When enabled, termcoder starts a
small web server so a phone (or any browser) on the same network can attach to
the running session. You keep working in the terminal; the phone mirrors the
same session and can also send messages and answer approvals. This is handy for
kicking off or steering a task from the couch while a slow local model works, or
approving a file write without walking back to the keyboard.

Install the extra:

```
pip install -e ".[remote]"
```

If you installed termcoder with pipx, include the extra when you install from
the source repository directory, for example:

```
pipx install -e ".[semantic,remote]" --force
```

Enable it for a single run with the flag:

```
termcoder --remote
```

Or turn it on in `.termcoder/config.toml`:

```
[remote]
enabled = true
host = "0.0.0.0"
port = 8642
token = ""
```

On start, termcoder prints a line such as
`remote: listening on http://192.168.1.20:8642/?token=abcd1234`. Open that
address in your phone's browser while it is on the same WiFi. The page shows the
session live: streamed replies, tool activity, and status lines. Type in the box
to send a message, exactly as if you had typed it in the terminal; your terminal
shows it as `you (phone)>`. When the agent asks to write a file or run a command,
the approval appears as a card on the phone with approve, allow-for-session, and
reject buttons (with an optional feedback field). The terminal and phone race to
answer: whoever responds first wins, the other side updates to show how it was
resolved, and a terminal answer still gets its usual feedback prompt on reject.

Reasoning display is a shared toggle. Use `/thinking` in the terminal or the
"thinking" checkbox on the phone, and the model's reasoning tokens stream in a
dim block on both at once (off by default so the view stays clean). If the phone
screen sleeps or the network drops, the page reconnects on its own and the
server replays the recent backlog so the view catches up.

While a turn is running the page shows a stop button, which stops the turn the
same way Esc does in the terminal.

Use `/remote` at any time to reprint the address, and see the remote status.

Security note: this is meant for a trusted home or office network. The URL
carries a token that is required to connect, and the server also checks that a
browser's Origin matches its Host to close off drive-by connections. That token
is the real gate: anyone who can reach the address and has the token can drive
the agent, including approving writes and commands. Leaving `token` empty
generates a fresh random token each session; set a fixed token only if you want
a stable URL and accept reusing the secret. Bind to `127.0.0.1` if you want the
server reachable only from the same machine.

## Test

```
pip install -e ".[dev]"
pytest
```

The test suite runs offline. It does not require any model, API key, or network
access, and does not import the model provider layer.

## E2E Test
To run end-to-end test (example):

```
export OPENAI_API_KEY=sk-proj-...
termcoder chat -w /path/to/a/test/workspace -m openai
```

## Project layout

```
src/termcoder/
  config.py        Configuration and the model registry.
  errors.py        Shared exception types.
  workspace/       Path validation that confines all file access.
  approval/        Approval types and unified diff generation (no UI code).
  tools/           The tool framework and the built-in tools.
  sandbox/         Command runners: host and rootless container, with a factory.
  context/         Token counting and conversation compaction.
  repomap/         Tree-sitter tag extraction, PageRank, the budgeted map.
  memory/          Project markdown memory (TERMCODER.md / AGENTS.md).
  skills/          SKILL.md loader and the read_skill tool (progressive disclosure).
  mcp/             MCP client, adapters that wrap server tools as tools, and
                   the record of server definitions you approved.
  web/             Web search tool over LiteLLM's unified search API.
  semantic/        Optional LanceDB semantic code search (chunker, index, tool).
  remote/          Optional LAN remote: event bus, events, server, phone page.
  platform_info.py OS and shell detection for prompts and command execution.
  config_env.py    Loads a workspace .env file into the environment.
  snapshots/       File snapshots and undo.
  llm/             Chat message helpers and the streaming think-tag filter.
  providers/       LiteLLM client and setup (the only place LiteLLM is used),
                   plus the Ollama capability lookup.
  text.py          Head-and-tail trimming of long output.
  cancel.py        The cancel token used to stop a running turn.
  sessions/        Per-chat JSON Lines storage, and saved long tool outputs.
  agent/           The agent loop and the system prompt.
  ui/              Rich rendering, the approval prompt, the REPL, the key
                   watcher for running turns, and the broadcasting renderer
                   plus interruptible prompt for remote.
  cli.py           The command-line entry point.
```

This structure leaves clear seams for later phases. The sandbox exposes a single
runner protocol, so a stronger isolation tier (such as a microVM) can be added
without touching the tool. Skills, MCP, and web search are now their own
modules, and a future read-only Explorer sub-agent would slot in as another
tool source. Supporting another repo map language means dropping one tags query
file into repomap/queries.
