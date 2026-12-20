"""Command-line interface.

``termcoder`` with no arguments starts an interactive chat in the current
directory. Subcommands cover listing models and sessions.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import typer

from .config import load_config
from .errors import TermcoderError
from .providers.setup import configure_litellm

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    help="termcoder: a privacy-first, terminal-native agentic coding assistant.",
)

_WORKSPACE_OPTION = typer.Option(
    None, "--workspace", "-w", help="Workspace directory the agent may access."
)
_MODEL_OPTION = typer.Option(
    None, "--model", "-m", help="Model name from the registry to use."
)
_REMOTE_OPTION = typer.Option(
    None,
    "--remote/--no-remote",
    help="Start the LAN remote control server for this session.",
)
_SHOW_OUTPUT_OPTION = typer.Option(
    None,
    "--show-output/--no-show-output",
    help="Show the output of commands the agent runs, not just the exit code.",
)
_SANDBOX_OPTION = typer.Option(
    None,
    "--sandbox/--no-sandbox",
    help=(
        "--no-sandbox runs the agent's commands directly on this machine "
        "instead of in the sandbox container. Unsafe: review every command."
    ),
)


def _workspace(path: Path | None) -> Path:
    return (path or Path.cwd()).resolve()


def _print_version(value: bool) -> None:
    if value:
        from . import __version__

        typer.echo(f"termcoder {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the termcoder version and exit.",
        callback=_print_version,
        is_eager=True,
    ),
) -> None:
    """Start interactive chat when no subcommand is given."""
    if ctx.invoked_subcommand is None:
        chat(workspace=None, model=None, remote=None, show_output=None, sandbox=None)


@app.command()
def chat(
    workspace: Path | None = _WORKSPACE_OPTION,
    model: str | None = _MODEL_OPTION,
    remote: bool | None = _REMOTE_OPTION,
    show_output: bool | None = _SHOW_OUTPUT_OPTION,
    sandbox: bool | None = _SANDBOX_OPTION,
) -> None:
    """Start an interactive coding session."""
    from .config_env import load_env_file
    from .ui.repl import run_repl

    workspace_path = _workspace(workspace)
    loaded = load_env_file(workspace_path)
    if loaded:
        typer.echo(f"Loaded {len(loaded)} secret(s) from .env: {', '.join(loaded)}")
    configure_litellm()
    try:
        config = load_config(workspace_path, model_override=model)
    except TermcoderError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    if remote is not None:
        config = replace(config, remote=replace(config.remote, enabled=remote))
    if show_output is not None:
        config = replace(
            config, command_output=replace(config.command_output, show=show_output)
        )
    if sandbox is False:
        config = replace(config, sandbox=replace(config.sandbox, backend="host"))
    elif sandbox is True and config.sandbox.backend.lower() == "host":
        config = replace(config, sandbox=replace(config.sandbox, backend="auto"))
    run_repl(config)


@app.command()
def models(workspace: Path | None = _WORKSPACE_OPTION) -> None:
    """List the configured models for a workspace."""
    config = load_config(_workspace(workspace))
    for name, model_config in config.models.items():
        marker = "*" if name == config.active_model else " "
        target = model_config.model
        typer.echo(f"{marker} {name:12s} {target}")


@app.command()
def sessions(workspace: Path | None = _WORKSPACE_OPTION) -> None:
    """List chat sessions stored for a workspace."""
    from .sessions.store import SessionStore

    config = load_config(_workspace(workspace))
    store = SessionStore(config.sessions_dir)
    found = store.list()
    if not found:
        typer.echo("No sessions yet.")
        return
    for meta in found:
        typer.echo(f"{meta.id}  {meta.model:10s}  {meta.title}")
