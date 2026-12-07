"""Command line for s2gate: config, doctor, route and the monitor."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Literal, cast

import typer
from rich.console import Console
from rich.table import Table

from s2gate._version import __version__
from s2gate.backends.decision import PROVIDERS, BackendError, DecisionClient
from s2gate.calibrate import calibrate_records, load_calibration_records, render_calibration
from s2gate.config import (
    OrchestratorConfig,
    S2GateConfig,
    global_config_path,
    ignored_workspace_config,
    load_config,
    resolve_decision_endpoint,
    write_default_config,
)
from s2gate.diff_context import build_context_from_git
from s2gate.monitor import JsonlEventSink, run_live_monitor, run_replay_monitor
from s2gate.orchestrator import AgentAttempt, EmptyCloudAttemptError, SystemOrchestrator
from s2gate.runner import run_git, run_worktree_task
from s2gate.verify import CommandVerifier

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


def _read_goal(goal: str | None, goal_file: Path | None) -> str:
    if goal is not None and goal_file is not None:
        raise ValueError("Specify either --goal or --goal-file, not both.")
    if goal_file is not None:
        if not goal_file.is_file():
            raise ValueError(f"Goal file not found: {goal_file}")
        return goal_file.read_text(encoding="utf-8")
    if goal is not None and goal.strip():
        return goal
    raise ValueError("Specify --goal or --goal-file.")


def _apply_cli_overrides(
    orch: OrchestratorConfig,
    *,
    provider: str | None = None,
    threshold: float | None = None,
    max_tokens: int | None = None,
    max_seconds: float | None = None,
    max_steps: int | None = None,
    on_checks_pass: str | None = None,
    risk_mode: str | None = None,
    split_large_diffs: bool | None = None,
    context_mode: str | None = None,
    max_diff_chars: int | None = None,
    max_context_chars: int | None = None,
) -> OrchestratorConfig:
    data = orch.model_dump()
    if provider is not None:
        cleaned_provider = provider.strip().lower()
        if cleaned_provider != data["decision_provider"]:
            data["decision_provider"] = cleaned_provider
            data["decision_base_url"] = ""
            data["decision_model"] = ""
            if threshold is None:
                data.pop("escalate_threshold", None)
    if threshold is not None:
        data["escalate_threshold"] = threshold
    if max_tokens is not None:
        data["max_system1_output_tokens"] = max_tokens
    if max_seconds is not None:
        data["max_system1_seconds"] = max_seconds
    if max_steps is not None:
        data["max_system1_steps"] = max_steps
    if on_checks_pass is not None:
        data["on_checks_pass"] = on_checks_pass.strip().lower()
    if risk_mode is not None:
        data["risk_mode"] = risk_mode.strip().lower()
    if split_large_diffs is not None:
        data["split_large_diffs"] = split_large_diffs
    if context_mode is not None:
        data["context_mode"] = context_mode.strip().lower()
    if max_diff_chars is not None:
        data["max_diff_chars"] = max_diff_chars
    if max_context_chars is not None:
        data["max_context_chars"] = max_context_chars
    return OrchestratorConfig.model_validate(data)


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
    extras: list[str] = []
    if orch.max_system1_seconds > 0:
        extras.append(f"time_cap={orch.max_system1_seconds:.0f}s")
    if orch.max_system1_steps > 0:
        extras.append(f"step_cap={orch.max_system1_steps}")
    if orch.verify_commands:
        extras.append(
            f"verify_checks={len(orch.verify_commands)} (on_pass={orch.on_checks_pass})"
        )
    if orch.split_large_diffs:
        extras.append("split_large_diffs=True")
    if orch.context_mode != "pre_patch":
        extras.append(f"context_mode={orch.context_mode}")
    if orch.max_context_chars != 12_000:
        extras.append(f"max_context_chars={orch.max_context_chars}")
    if orch.max_diff_chars != 16_000:
        extras.append(f"max_diff_chars={orch.max_diff_chars}")
    if orch.retry_threshold is not None:
        extras.append(f"retry_threshold={orch.retry_threshold:.2f}")
    if orch.retry_on_failure:
        extras.append("retry_on_failure=True")
    extra_suffix = (", " + ", ".join(extras)) if extras else ""
    if orch.decision_provider == "none":
        table.add_row(
            "Gate settings",
            "[green]Configured[/]",
            (
                "provider=none (rules-only), "
                f"output_token_cap={cap if cap > 0 else 'off'}"
                f"{extra_suffix}"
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
            f"risk_mode={orch.risk_mode}, "
            f"escalate_threshold={orch.escalate_threshold:.2f}, "
            f"output_token_cap={cap if cap > 0 else 'off'}, "
            f"on_decision_error={orch.on_decision_error}"
            f"{extra_suffix}"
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


@app.command("judge")
def judge_cmd(
    goal: str | None = typer.Option(None, "--goal", "-g", help="Task or issue description"),
    goal_file: Path | None = typer.Option(None, "--goal-file", help="File containing the task goal"),
    diff: str | None = typer.Option(
        None,
        "--diff",
        "-d",
        help="Path to unified diff file, '-' for stdin, or omit to read `git diff <rev>`",
    ),
    repo: Path | None = typer.Option(
        None, "--repo", "-r", help="Repository directory (default: cwd)"
    ),
    rev: str = typer.Option("HEAD", "--rev", help="Base git revision for context/worktree checks"),
    verify: list[str] | None = typer.Option(
        None, "--verify", "-v", help="Verification command to run before the decision model (repeatable)"
    ),
    verify_in_worktree: bool = typer.Option(
        False,
        "--verify-in-worktree",
        help="Apply --diff into a clean detached git worktree at --rev before running checks",
    ),
    on_checks_pass: str | None = typer.Option(
        None, "--on-checks-pass", help="'continue' (ask decision model) or 'accept' (keep local)"
    ),
    tokens_out: int = typer.Option(0, "--tokens-out", help="System 1 output tokens produced"),
    steps: int = typer.Option(0, "--steps", help="System 1 steps taken"),
    seconds: float = typer.Option(0.0, "--seconds", help="System 1 elapsed seconds"),
    incomplete: bool = typer.Option(False, "--incomplete", help="Mark attempt as unfinished"),
    threshold: float | None = typer.Option(None, "--threshold", "-t", help="Escalation cutoff override"),
    risk_mode: str | None = typer.Option(
        None, "--risk-mode", help="Risk aggregation mode: p_fails, score5, blend, or hybrid"
    ),
    split_large_diffs: bool = typer.Option(
        False,
        "--split-large-diffs",
        help="Score multi-file patches per file when larger than char budget",
    ),
    context_mode: str | None = typer.Option(
        None, "--context-mode", help="Source context builder mode: pre_patch, post_patch, or full_file"
    ),
    max_context_chars: int | None = typer.Option(
        None, "--max-context-chars", help="Decision source context character budget (0 for diff-only)"
    ),
    max_tokens: int | None = typer.Option(None, "--max-tokens", help="Output-token cap override"),
    max_seconds: float | None = typer.Option(None, "--max-seconds", help="Wall-clock cap override"),
    provider: str | None = typer.Option(None, "--provider", help="Decision provider override"),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Workspace dir for .s2gate.toml"),
    as_json: bool = typer.Option(False, "--json", help="Print full AttemptEvaluation JSON"),
) -> None:
    """Evaluate a local patch with verification checks, rules, and the decision model.

    Exits 0 when accepted on System 1, 2 when escalated to System 2, and 1 on error.
    """
    repo_root = (repo or Path.cwd()).expanduser().resolve()
    ws = (workspace or repo_root).expanduser().resolve()
    try:
        goal_text = _read_goal(goal, goal_file)
        cfg = _load(ws)
        orch = _apply_cli_overrides(
            cfg.orchestrator,
            provider=provider,
            threshold=threshold,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
            on_checks_pass=on_checks_pass,
            risk_mode=risk_mode,
            split_large_diffs=True if split_large_diffs else None,
            context_mode=context_mode,
            max_context_chars=max_context_chars,
        )
    except (ValueError, OSError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    is_git_repo = run_git(["rev-parse", "--git-dir"], cwd=repo_root).returncode == 0
    if diff == "-":
        diff_text = sys.stdin.read()
    elif diff is not None:
        diff_path = Path(diff).expanduser()
        if not diff_path.is_file():
            console.print(f"[red]Diff file not found: {diff_path}[/]")
            raise typer.Exit(code=1)
        diff_text = diff_path.read_text(encoding="utf-8", errors="replace")
    else:
        if not is_git_repo:
            console.print("[red]Not a git repository and --diff was not provided.[/]")
            raise typer.Exit(code=1)
        res = run_git(["diff", "--no-ext-diff", rev], cwd=repo_root)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            console.print(f"[red]git diff failed: {err}[/]")
            raise typer.Exit(code=1)
        diff_text = res.stdout.decode("utf-8", errors="replace")

    if verify_in_worktree and not is_git_repo:
        console.print("[red]--verify-in-worktree requires a git repository.[/]")
        raise typer.Exit(code=1)

    verify_cmds = list(verify or []) or list(orch.verify_commands)
    verifier = (
        CommandVerifier(
            verify_cmds,
            cwd=repo_root,
            apply_diff_in_worktree=verify_in_worktree,
            base_rev=rev,
            timeout_seconds=orch.verify_timeout_seconds,
        )
        if verify_cmds
        else None
    )

    context = ""
    if diff_text.strip() and is_git_repo and orch.max_context_chars > 0:
        context = build_context_from_git(
            diff_text,
            repo_root,
            rev=rev,
            max_context_chars=orch.max_context_chars,
            mode=orch.context_mode,
        )

    attempt = AgentAttempt(
        diff=diff_text,
        completed=not incomplete,
        exit_status="Incomplete" if incomplete else "Submitted",
        context=context,
        steps=steps,
        tokens_out=tokens_out,
        seconds=seconds,
    )

    try:
        gate = SystemOrchestrator.from_config(orch, workspace=repo_root, verifier=verifier)
        verdict = asyncio.run(gate.judge(goal_text, attempt))
    except BackendError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(verdict.model_dump_json(indent=2))
    else:
        tag = "[bold red]ESCALATE -> SYSTEM 2[/]" if verdict.should_escalate else "[bold green]ACCEPT -> SYSTEM 1[/]"
        risk_str = f"  risk={verdict.risk:.3f}" if verdict.risk is not None else ""
        console.print(
            f"{tag}  decided_by={verdict.decided_by}  p_fails={verdict.p_fails:.3f}"
            f"{risk_str}  reason={verdict.reason}"
        )
        if verdict.verification is not None and not verdict.verification.passed:
            console.print(verdict.verification.failure_report(max_chars=1200))

    if verdict.should_escalate:
        raise typer.Exit(code=2)


@app.command("run")
def run_cmd(
    goal: str | None = typer.Option(None, "--goal", "-g", help="Task or issue description"),
    goal_file: Path | None = typer.Option(None, "--goal-file", help="File containing the task goal"),
    s1_cmd: str = typer.Option(..., "--s1-cmd", help="Shell command running local System 1 agent"),
    s2_cmd: str = typer.Option(..., "--s2-cmd", help="Shell command running cloud System 2 agent"),
    repo: Path | None = typer.Option(None, "--repo", "-r", help="Git repository root (default: cwd)"),
    rev: str = typer.Option("HEAD", "--rev", help="Base git revision to branch worktrees from"),
    s1_upstream: str = typer.Option(
        "",
        "--s1-upstream",
        help="Optional local OpenAI-compatible URL to meter via TokenCapProxy (exports OPENAI_BASE_URL)",
    ),
    verify: list[str] | None = typer.Option(
        None, "--verify", "-v", help="Verification command run inside S1 worktree (repeatable)"
    ),
    on_checks_pass: str | None = typer.Option(
        None, "--on-checks-pass", help="'continue' (ask decision model) or 'accept'"
    ),
    threshold: float | None = typer.Option(None, "--threshold", "-t", help="Escalation cutoff override"),
    risk_mode: str | None = typer.Option(
        None, "--risk-mode", help="Risk aggregation mode: p_fails, score5, blend, or hybrid"
    ),
    split_large_diffs: bool = typer.Option(
        False,
        "--split-large-diffs",
        help="Score multi-file patches per file when larger than char budget",
    ),
    context_mode: str | None = typer.Option(
        None, "--context-mode", help="Source context builder mode: pre_patch, post_patch, or full_file"
    ),
    max_context_chars: int | None = typer.Option(
        None, "--max-context-chars", help="Decision source context character budget (0 for diff-only)"
    ),
    max_tokens: int | None = typer.Option(None, "--max-tokens", help="Live/post S1 output token cap"),
    max_seconds: float | None = typer.Option(None, "--max-seconds", help="Live S1 wall-clock limit"),
    max_steps: int | None = typer.Option(None, "--max-steps", help="Live/post S1 step limit"),
    provider: str | None = typer.Option(None, "--provider", help="Decision provider override"),
    events: Path | None = typer.Option(None, "--events", help="Append JsonlEventSink telemetry here"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write final unified diff to path"),
    apply_patch: bool = typer.Option(False, "--apply", help="Apply winning patch cleanly to --repo"),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Workspace dir for .s2gate.toml"),
    as_json: bool = typer.Option(False, "--json", help="Print full OrchestratorOutcome JSON"),
) -> None:
    """Run local S1 -> checks/gate -> cloud S2 in isolated git worktrees."""
    repo_root = (repo or Path.cwd()).expanduser().resolve()
    ws = (workspace or repo_root).expanduser().resolve()
    try:
        goal_text = _read_goal(goal, goal_file)
        cfg = _load(ws)
        orch = _apply_cli_overrides(
            cfg.orchestrator,
            provider=provider,
            threshold=threshold,
            max_tokens=max_tokens,
            max_seconds=max_seconds,
            max_steps=max_steps,
            on_checks_pass=on_checks_pass,
            risk_mode=risk_mode,
            split_large_diffs=True if split_large_diffs else None,
            context_mode=context_mode,
            max_context_chars=max_context_chars,
        )
        sink = JsonlEventSink(events) if events is not None else None
        gate = SystemOrchestrator.from_config(orch, workspace=repo_root, on_event=sink)
        pass_policy: Literal["continue", "accept"] | None = None
        if on_checks_pass is not None:
            pass_policy = cast(Literal["continue", "accept"], orch.on_checks_pass)
        outcome = asyncio.run(
            run_worktree_task(
                orchestrator=gate,
                goal=goal_text,
                repo_dir=repo_root,
                s1_cmd=s1_cmd,
                s2_cmd=s2_cmd,
                base_rev=rev,
                s1_upstream_url=s1_upstream,
                verify_commands=list(verify or []),
                verify_timeout_seconds=orch.verify_timeout_seconds,
                on_checks_pass=pass_policy,
                context_mode=orch.context_mode,
                max_context_chars=orch.max_context_chars,
                output_patch=output,
                apply_patch=apply_patch,
            )
        )
    except (ValueError, OSError, RuntimeError, BackendError, EmptyCloudAttemptError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(outcome.model_dump_json(indent=2))
        return

    color = "cyan" if outcome.escalated else "green"
    console.print(
        f"[bold {color}]selected={outcome.selected_system}[/] "
        f"decided_by={outcome.post_eval.decided_by} "
        f"tokens_out={outcome.system1.tokens_out} "
        f"s1={outcome.system1_seconds:.2f}s s2={outcome.system2_seconds:.2f}s"
    )
    console.print(f"reason: {outcome.post_eval.reason}")


@app.command("calibrate")
def calibrate_cmd(
    input_path: Path = typer.Argument(
        ..., help="Saved benchmark JSON report or JsonlEventSink .jsonl event log"
    ),
    rescore: Path | None = typer.Option(
        None, "--rescore", help="Optional rescore JSON (e.g. rescore-pro-d3.json) to merge p_fails"
    ),
    target_recall: float = typer.Option(
        0.95, "--target-recall", help="Minimum recall vs System 2 ceiling for threshold selection"
    ),
    risk_mode: str = typer.Option(
        "auto",
        "--risk-mode",
        help="Risk mode to calibrate: auto, p_fails, score5, blend, or hybrid",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print JSON calibration report"),
) -> None:
    """Sweep thresholds, token caps, and wall-clock caps on your saved runs."""
    if not input_path.is_file():
        console.print(f"[red]Input file not found: {input_path}[/]")
        raise typer.Exit(code=1)
    if rescore is not None and not rescore.is_file():
        console.print(f"[red]Rescore file not found: {rescore}[/]")
        raise typer.Exit(code=1)
    if not (0.0 < target_recall <= 1.0):
        console.print("[red]--target-recall must be in (0.0, 1.0].[/]")
        raise typer.Exit(code=1)
    cleaned_mode = risk_mode.strip().lower()
    if cleaned_mode not in ("auto", "p_fails", "score5", "blend", "hybrid"):
        console.print(
            "[red]--risk-mode must be one of: auto, p_fails, score5, blend, hybrid.[/]"
        )
        raise typer.Exit(code=1)

    kind, records = load_calibration_records(input_path, rescore_path=rescore)
    if not records:
        console.print(f"[red]No calibration records found in {input_path} ({kind}).[/]")
        raise typer.Exit(code=1)
    summary = calibrate_records(
        records,
        target_recall=target_recall,
        risk_mode=cast(Literal["p_fails", "score5", "blend", "hybrid", "auto"], cleaned_mode),
    )
    summary["source"] = str(input_path)
    summary["source_kind"] = kind

    if as_json:
        typer.echo(json.dumps(summary, indent=2))
        return
    render_calibration(summary, console)
