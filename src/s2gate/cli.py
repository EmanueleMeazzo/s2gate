"""CLI for System 1 -> Decision Model -> System 2 routing and orchestrator config."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from s2gate import __version__
from s2gate.backends.decision import BackendError, DecisionClient
from s2gate.config import (
    global_config_path,
    load_config,
    resolve_decision_endpoint,
    write_default_config,
)
from s2gate.monitor import run_live_monitor, run_replay_monitor

app = typer.Typer(
    name="s2gate",
    help="s2gate — System 1 -> Decision Model -> System 2 cost-saving orchestrator.",
    no_args_is_help=True,
)
config_app = typer.Typer(help="Inspect and initialize ~/.s2gate/config.toml.")
app.add_typer(config_app, name="config")

console = Console()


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
        None, "--threshold", "-t", help="Escalation probability cutoff"
    ),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON result"),
) -> None:
    """Ask the configured decision model whether to route a task to System 1 or System 2."""
    ws = (workspace or Path.cwd()).expanduser().resolve()
    cfg = load_config(workspace=ws)
    orch = cfg.orchestrator
    base_url, api_key = resolve_decision_endpoint(orch)
    cutoff = orch.pre_route_threshold if threshold is None else threshold
    try:
        client = DecisionClient(
            provider=orch.decision_provider,
            base_url=base_url,
            model=orch.decision_model,
            api_key=api_key,
            timeout_seconds=orch.timeout_seconds,
        )
        res = asyncio.run(client.route_task(task, context, threshold=cutoff))
    except BackendError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    if as_json:
        console.print(res.model_dump_json(indent=2))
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
    console.print(f"Wrote orchestrator config to [cyan]{target}[/]")


@config_app.command("show")
def config_show(
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Workspace dir for .s2gate.toml"
    ),
) -> None:
    """Print effective orchestrator configuration as JSON (secret keys masked)."""
    ws = (workspace or Path.cwd()).expanduser().resolve()
    cfg = load_config(workspace=ws)
    redacted = cfg.model_dump(mode="json")
    if redacted.get("orchestrator", {}).get("decision_api_key"):
        redacted["orchestrator"]["decision_api_key"] = "***"
    console.print_json(data=redacted)


@app.command("doctor")
def doctor(
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Workspace dir for .s2gate.toml"
    ),
) -> None:
    """Check Python runtime, config file, and orchestrator decision endpoint readiness."""
    ws = (workspace or Path.cwd()).expanduser().resolve()
    cfg = load_config(workspace=ws)
    orch = cfg.orchestrator
    base_url, api_key = resolve_decision_endpoint(orch)
    cfg_path = global_config_path()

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
    table.add_row(
        "Orchestrator policy",
        "[green]Configured[/]",
        (
            f"policy={orch.policy}, provider={orch.decision_provider}, model={orch.decision_model}, "
            f"fluency_cap={orch.max_system1_output_tokens}, escalate={orch.escalate_threshold:.2f}"
        ),
    )
    table.add_row(
        "Decision endpoint",
        "[green]OK[/]" if base_url else "[red]Missing[/]",
        base_url or "Set [orchestrator].decision_base_url or ANTHROPIC_FOUNDRY_BASE_URL",
    )
    if orch.decision_provider == "azure_foundry":
        key_status = "[green]Set[/]" if api_key else "[red]Missing[/]"
        key_detail = f"{orch.decision_api_key_env} ({'present' if api_key else 'empty'})"
    else:
        key_status = "[green]Not required[/]"
        key_detail = "Local vLLM-SR endpoint"
    table.add_row("Decision credentials", key_status, key_detail)
    console.print(table)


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
    """Watch live System 1 -> Decision Gate -> System 2 routing or replay saved benchmarks."""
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
