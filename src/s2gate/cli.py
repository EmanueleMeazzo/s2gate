"""Command line for s2gate: config, doctor, route and the monitor."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from s2gate._version import __version__
from s2gate.backends.decision import PROVIDERS, BackendError, DecisionClient
from s2gate.config import (
    OrchestratorConfig,
    S2GateConfig,
    global_config_path,
    ignored_workspace_config,
    load_config,
    resolve_decision_endpoint,
    write_default_config,
)
from s2gate.monitor import run_live_monitor, run_replay_monitor

app = typer.Typer(
    name="s2gate",
    help="s2gate: try a coding task on a local model first, call the cloud model only when needed.",
    no_args_is_help=True,
)
config_app = typer.Typer(help="Inspect and initialize ~/.s2gate/config.toml.")
app.add_typer(config_app, name="config")

console = Console()


def _ignored_file_notice(workspace: Path) -> str:
    """One line saying the repository's file is not read, or an empty string."""
    ignored = ignored_workspace_config(workspace)
    if ignored is None:
        return ""
    return (
        f"{ignored} is not read: add {workspace.as_posix()!r} to trusted_workspaces "
        f"in {global_config_path()} to use it"
    )


def _load(workspace: Path) -> S2GateConfig:
    """Load the settings for a workspace, saying on standard error when its file is ignored."""
    notice = _ignored_file_notice(workspace)
    if notice:
        typer.echo(f"note: {notice}", err=True)
    return load_config(workspace=workspace)


def _client(orch: OrchestratorConfig, *, max_attempts: int = 4) -> DecisionClient:
    if orch.decision_provider == "none":
        raise BackendError("No decision provider configured (decision_provider='none')")
    base_url, api_key = resolve_decision_endpoint(orch)
    return DecisionClient(
        provider=orch.decision_provider,
        base_url=base_url,
        model=orch.decision_model,
        api_key=api_key,
        timeout_seconds=orch.timeout_seconds,
        max_attempts=max_attempts,
    )


@app.command("route")
def route_cmd(
    task: str = typer.Argument(
        ..., help="Task or issue description to classify for System 1 vs System 2"
    ),
    context: str = typer.Option("", "--context", "-c", help="Optional code/workspace context"),
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Workspace dir for .s2gate.toml"
    ),
    threshold: float | None = typer.Option(
        None, "--threshold", "-t", help="Cutoff on p_system2 (default: pre_route_threshold)"
    ),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON result"),
) -> None:
    """Ask the decision model about a task before any attempt (the weaker signal)."""
    ws = (workspace or Path.cwd()).expanduser().resolve()
    cfg = _load(ws)
    orch = cfg.orchestrator
    if orch.decision_provider == "none":
        console.print("[red]`s2gate route` requires a decision provider (current decision_provider='none').[/]")
        raise typer.Exit(code=1)
    cutoff = orch.pre_route_threshold if threshold is None else threshold
    try:
        res = asyncio.run(_client(orch).route_task(task, context, threshold=cutoff))
    except BackendError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    if as_json:
        # Plain stdout: Rich would wrap long lines and break the JSON when piped.
        typer.echo(res.model_dump_json(indent=2))
        return
    color = "yellow" if res.choice == "system2" else "green"
    console.print(
        f"[bold {color}]route={res.choice}[/] p_system2={res.p_system2:.3f} "
        f"(cutoff={cutoff:.2f}, confidence={res.confidence:.3f}, {res.seconds:.3f}s)"
    )


@config_app.command("init")
def config_init(
    path: Path | None = typer.Option(None, help="Target config path (defaults to ~/.s2gate/config.toml)"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing config"),
) -> None:
    """Create starter ~/.s2gate/config.toml."""
    target = write_default_config(path or global_config_path(), overwrite=force)
    console.print(f"Wrote config to [cyan]{target}[/]")


@config_app.command("show")
def config_show(
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Workspace dir for .s2gate.toml"
    ),
) -> None:
    """Print the configuration in effect as JSON (secret keys masked)."""
    ws = (workspace or Path.cwd()).expanduser().resolve()
    cfg = _load(ws)
    redacted = cfg.model_dump(mode="json")
    if redacted.get("orchestrator", {}).get("decision_api_key"):
        redacted["orchestrator"]["decision_api_key"] = "***"
    console.print_json(data=redacted)


@app.command("doctor")
def doctor(
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Workspace dir for .s2gate.toml"
    ),
    ping: bool = typer.Option(
        False, "--ping", help="Send one small request to the decision endpoint"
    ),
) -> None:
    """Show the settings in effect and what is missing. Exits 1 when something is."""
    ws = (workspace or Path.cwd()).expanduser().resolve()
    cfg = load_config(workspace=ws)
    orch = cfg.orchestrator
    cfg_path = global_config_path()
    problems = 0

    table = Table(title=f"s2gate v{__version__} Doctor")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row("Python", "[green]OK[/]", sys.version.split()[0])
    table.add_row(
        "Config file",
        "[green]Found[/]" if cfg_path.is_file() else "[yellow]Defaults[/]",
        str(cfg_path),
    )
    if notice := _ignored_file_notice(ws):
        table.add_row("Repository config", "[yellow]Ignored[/]", notice)
    elif (ws / ".s2gate.toml").is_file():
        table.add_row("Repository config", "[green]Read[/]", str(ws / ".s2gate.toml"))
    cap = orch.max_system1_output_tokens
    if orch.decision_provider == "none":
        table.add_row(
            "Gate settings",
            "[green]Configured[/]",
            (
                "provider=none (rules-only), "
                f"output_token_cap={cap if cap > 0 else 'off'}"
            ),
        )
        table.add_row("Decision endpoint", "[green]Disabled[/]", "Rules-only mode")
        table.add_row("Decision credentials", "[green]Not required[/]", "Rules-only mode")
        if ping:
            table.add_row("Decision reply", "[yellow]Skipped[/]", "Rules-only mode")
        console.print(table)
        return

    spec = PROVIDERS[orch.decision_provider]
    base_url, api_key = resolve_decision_endpoint(orch)
    table.add_row(
        "Gate settings",
        "[green]Configured[/]",
        (
            f"provider={orch.decision_provider}, model={orch.decision_model}, "
            f"escalate_threshold={orch.escalate_threshold:.2f}, "
            f"output_token_cap={cap if cap > 0 else 'off'}, "
            f"on_decision_error={orch.on_decision_error}"
        ),
    )
    if not base_url:
        problems += 1
    table.add_row(
        "Decision endpoint",
        "[green]OK[/]" if base_url else "[red]Missing[/]",
        base_url or "Set [orchestrator].decision_base_url or S2GATE_DECISION_BASE_URL",
    )
    if spec.key_required:
        if not api_key:
            problems += 1
        key_status = "[green]Set[/]" if api_key else "[red]Missing[/]"
        variables = " or ".join(dict.fromkeys(v for v in (orch.decision_api_key_env, spec.key_env) if v))
        key_detail = f"{variables} ({'present' if api_key else 'empty'})"
    else:
        key_status = "[green]Not required[/]"
        key_detail = "Local vLLM-SR endpoint"
    table.add_row("Decision credentials", key_status, key_detail)

    if ping and problems == 0:
        client = _client(orch, max_attempts=1)
        try:
            asyncio.run(
                client.query(
                    "Connectivity check.",
                    {"ok": {"type": "noul", "instructions": "Is this a connectivity check?"}},
                )
            )
            table.add_row("Decision reply", "[green]OK[/]", f"answered in {client.last_seconds:.2f}s")
        except BackendError as exc:
            problems += 1
            table.add_row("Decision reply", "[red]Failed[/]", str(exc)[:200])
    elif ping:
        table.add_row("Decision reply", "[yellow]Skipped[/]", "Fix the rows above first")

    console.print(table)
    if problems:
        raise typer.Exit(code=1)


@app.command("monitor")
def monitor_cmd(
    log_file: Path | None = typer.Argument(
        None, help="JSONL event log written by JsonlEventSink"
    ),
    replay: Path | None = typer.Option(
        None, "--replay", "-r", help="Replay a saved benchmark JSON report"
    ),
    threshold: float = typer.Option(
        0.60, "--threshold", "-t", help="Escalation cutoff for --replay"
    ),
    max_tokens: int = typer.Option(
        0, "--max-tokens", help="Output-token cap for --replay (0 = off)"
    ),
    speed: float = typer.Option(
        0.25, "--speed", help="Seconds per replay step (0 = jump to final)"
    ),
    once: bool = typer.Option(False, "--once", help="Render a single snapshot and exit"),
) -> None:
    """Watch the gate's decisions live, or replay a saved benchmark report."""
    if (log_file is None) == (replay is None):
        console.print("[red]Specify either a JSONL log file or --replay <report.json>.[/]")
        raise typer.Exit(code=1)
    if replay is not None:
        if not replay.is_file():
            console.print(f"[red]Replay file not found: {replay}[/]")
            raise typer.Exit(code=1)
        run_replay_monitor(
            replay,
            threshold=threshold,
            max_tokens=max_tokens,
            speed=speed,
            once=once,
            console=console,
        )
        return
    assert log_file is not None
    run_live_monitor(log_file, once=once, console=console)
