"""Lightweight Rich terminal monitor and JSONL event sink for s2gate."""

from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from s2gate._version import __version__
from s2gate.orchestrator import AgentAttempt, rule_escalation


def _supports_utf8(console: Console | None = None) -> bool:
    enc = ""
    if console is not None and console.encoding:
        enc = console.encoding
    elif getattr(sys.stdout, "encoding", None):
        enc = sys.stdout.encoding or ""
    return "utf" in enc.lower()


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _format_ts(raw_ts: str) -> str:
    if not raw_ts:
        return datetime.now().strftime("%H:%M:%S")
    try:
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%H:%M:%S")
    except ValueError:
        return raw_ts[:8]


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, value))


class JsonlEventSink:
    """Thread-safe callable sink that appends `SystemOrchestrator` events to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def __call__(self, event: dict[str, Any]) -> None:
        record = dict(event)
        record.setdefault("ts", datetime.now(UTC).isoformat())
        line = json.dumps(record, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()


@dataclass
class LogEntry:
    """Single completed routing row shown in the Live Routing Log table."""

    index: int
    ts_short: str
    route: Literal["s1", "s1_to_s2"]
    p_fails: float | None
    tokens_out: int
    cloud_usd: float
    task: str
    resolved: bool | None = None


@dataclass
class MonitorState:
    """Live or replayed state rendered by `render_monitor`."""

    source_label: str = ""
    mode: Literal["LIVE", "REPLAY"] = "LIVE"
    escalate_threshold: float = 0.60
    max_system1_output_tokens: int = 0
    s1_label: str = "Local model ($0.00)"
    s2_label: str = "Cloud model"
    decision_label: str = "decision-1"
    phase: Literal[
        "idle", "s1_working", "gate_scoring", "s2_working", "accepted", "escalated"
    ] = "idle"
    active_goal: str = ""
    last_p_fails: float | None = None
    last_p_system2: float | None = None
    last_reason: str = ""
    last_tokens_out: int = 0
    last_s2_usd: float = 0.0
    last_exit_status: str = ""
    tasks_total: int = 0
    s1_kept: int = 0
    escalated: int = 0
    aborted_early: int = 0
    check_failures: int = 0
    retries_run: int = 0
    pairwise_runs: int = 0
    cloud_usd: float = 0.0
    decision_usd: float = 0.0
    baseline_s2_usd: float | None = None
    resolved_count: int | None = None
    expected_total: int | None = None
    log: list[LogEntry] = field(default_factory=list)
    tick: int = 0
    _pending_legacy: dict[str, Any] | None = field(default=None, repr=False)
    _running: set[str] = field(default_factory=set, repr=False)

    @property
    def running(self) -> int:
        """Tasks that have started and not finished, among the events that carry a task id."""
        return len(self._running)

    def _sync_settings(self, payload: dict[str, Any]) -> None:
        if payload.get("escalate_threshold") is not None:
            self.escalate_threshold = float(payload["escalate_threshold"])
        if payload.get("max_system1_output_tokens") is not None:
            self.max_system1_output_tokens = int(payload["max_system1_output_tokens"])

    def _commit_completed(self, ts_short: str, payload: dict[str, Any]) -> None:
        selected = str(payload.get("selected_system") or "system1")
        p_fails = _opt_float(payload.get("p_fails"))
        p_system2 = _opt_float(payload.get("p_system2"))
        # A task's own count, even when it is 0; the last one seen only for events without it.
        tokens_out = int(payload["tokens_out"] if "tokens_out" in payload else self.last_tokens_out)
        s2_usd = float(payload.get("s2_usd") or 0.0)
        dec_usd = float(payload.get("decision_usd") or 0.0)
        base_usd = _opt_float(payload.get("baseline_s2_usd"))
        resolved = payload.get("resolved")
        goal = str(payload.get("goal") or self.active_goal or "task")

        self.tasks_total += 1
        if selected == "system1":
            self.s1_kept += 1
            self.phase = "accepted"
            route: Literal["s1", "s1_to_s2"] = "s1"
        else:
            self.escalated += 1
            self.phase = "escalated"
            route = "s1_to_s2"

        self.cloud_usd += s2_usd
        self.decision_usd += dec_usd
        if base_usd is not None:
            self.baseline_s2_usd = (self.baseline_s2_usd or 0.0) + base_usd
        if isinstance(resolved, bool):
            self.resolved_count = (self.resolved_count or 0) + (1 if resolved else 0)

        self.active_goal = goal
        if p_fails is not None:
            self.last_p_fails = p_fails
        if p_system2 is not None:
            self.last_p_system2 = p_system2
        self.last_tokens_out = tokens_out
        self.last_s2_usd = s2_usd
        if payload.get("reason"):
            self.last_reason = str(payload["reason"])
        if payload.get("exit_status"):
            self.last_exit_status = str(payload["exit_status"])

        self.log.append(
            LogEntry(
                index=self.tasks_total,
                ts_short=ts_short,
                route=route,
                p_fails=p_fails,
                tokens_out=tokens_out,
                cloud_usd=s2_usd,
                task=goal,
                resolved=resolved if isinstance(resolved, bool) else None,
            )
        )

    def flush_pending(self) -> None:
        """Commit a trailing decision event that never got its `orchestrator_task_done`.

        Only events without a task id are held this way (logs written by 0.5.0). An event with
        a task id is counted when its `orchestrator_task_done` arrives, and not before, so two
        tasks that run at the same time are each counted once.
        """
        if self._pending_legacy is None:
            return
        ev = self._pending_legacy
        self._pending_legacy = None
        ev_type = str(ev.get("event_type") or "")
        payload = ev.get("payload") or {}
        ts_short = _format_ts(str(ev.get("ts") or ""))
        if ev_type == "orchestrator_accept_s1":
            merged = {
                **payload,
                "selected_system": "system1",
                "escalated": False,
                "s2_usd": 0.0,
                "reason": payload.get("reason") or ev.get("summary") or "accepted System 1",
            }
            self._commit_completed(ts_short, merged)
        elif ev_type == "orchestrator_escalate":
            merged = {
                **payload,
                "selected_system": "system2",
                "escalated": True,
                "s2_usd": float(payload.get("s2_usd") or 0.0),
                "reason": payload.get("reason") or ev.get("summary") or "escalated to System 2",
            }
            self._commit_completed(ts_short, merged)

    def apply_event(self, event: dict[str, Any]) -> None:
        """Apply one orchestrator JSON event to the monitor state."""
        ev_type = str(event.get("event_type") or "")
        payload = event.get("payload") or {}
        ts_short = _format_ts(str(event.get("ts") or ""))
        task_id = str(event.get("task_id") or "")
        self.tick += 1
        self._sync_settings(payload)

        if ev_type == "orchestrator_s1_start":
            if task_id:
                self._running.add(task_id)
            else:
                self.flush_pending()
            self.phase = "s1_working"
            if payload.get("goal"):
                self.active_goal = str(payload["goal"])
            self.last_reason = "Local model attempting task..."
            self.last_tokens_out = 0
            self.last_s2_usd = 0.0
            self.last_exit_status = ""
            return

        if ev_type == "orchestrator_s1_abort":
            self.phase = "s2_working"
            self.aborted_early += 1
            self.last_p_fails = 1.0
            self.last_p_system2 = 1.0
            self.last_reason = str(payload.get("reason") or event.get("summary") or "Aborted System 1 early")
            if payload.get("tokens_out") is not None:
                self.last_tokens_out = int(payload["tokens_out"])
            if payload.get("exit_status"):
                self.last_exit_status = str(payload["exit_status"])
            if payload.get("goal"):
                self.active_goal = str(payload["goal"])
            return

        if ev_type == "orchestrator_gate_start":
            self.phase = "gate_scoring"
            if payload.get("goal"):
                self.active_goal = str(payload["goal"])
            self.last_tokens_out = int(payload.get("tokens_out") or 0)
            self.last_exit_status = str(payload.get("exit_status") or "")
            self.last_reason = "Decision model scoring attempt..."
            return

        if ev_type == "orchestrator_verify_done":
            if payload.get("passed") is False:
                self.check_failures += 1
            if payload.get("summary"):
                self.last_reason = str(payload["summary"])
            elif event.get("summary"):
                self.last_reason = str(event["summary"])
            return

        if ev_type == "orchestrator_s1_retry":
            self.retries_run += 1
            self.phase = "gate_scoring"
            self.last_p_fails = _opt_float(payload.get("p_fails"))
            if payload.get("tokens_out") is not None:
                self.last_tokens_out = int(payload["tokens_out"])
            if payload.get("goal"):
                self.active_goal = str(payload["goal"])
            if event.get("summary"):
                self.last_reason = str(event["summary"])
            return

        if ev_type == "orchestrator_pairwise":
            self.pairwise_runs += 1
            if event.get("summary"):
                self.last_reason = str(event["summary"])
            return

        if ev_type == "orchestrator_accept_s1":
            self.phase = "accepted"
            self.last_p_fails = _opt_float(payload.get("p_fails"))
            self.last_p_system2 = _opt_float(payload.get("p_system2"))
            self.last_reason = str(payload.get("reason") or event.get("summary") or "Accepted System 1")
            if payload.get("tokens_out") is not None:
                self.last_tokens_out = int(payload["tokens_out"])
            if payload.get("goal"):
                self.active_goal = str(payload["goal"])
            if not task_id:
                self._pending_legacy = event
            return

        if ev_type == "orchestrator_escalate":
            self.phase = "s2_working"
            self.last_p_fails = _opt_float(payload.get("p_fails"))
            self.last_p_system2 = _opt_float(payload.get("p_system2"))
            self.last_reason = str(payload.get("reason") or event.get("summary") or "Escalating to System 2")
            if payload.get("tokens_out") is not None:
                self.last_tokens_out = int(payload["tokens_out"])
            if payload.get("exit_status"):
                self.last_exit_status = str(payload["exit_status"])
            if payload.get("goal"):
                self.active_goal = str(payload["goal"])
            if not task_id:
                self._pending_legacy = event
            return

        if ev_type == "orchestrator_s2_start":
            self.phase = "s2_working"
            if payload.get("goal"):
                self.active_goal = str(payload["goal"])
            if payload.get("reason"):
                self.last_reason = str(payload["reason"])
            return

        if ev_type == "orchestrator_task_done":
            if task_id:
                self._running.discard(task_id)
            else:
                self._pending_legacy = None
            self._commit_completed(ts_short, payload)


def load_replay_events(
    path: Path, *, threshold: float = 0.60, max_tokens: int = 0
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build replay metadata and lifecycle events from a saved benchmark JSON report."""
    report = json.loads(path.read_text(encoding="utf-8"))
    items = [it for it in (report.get("items") or []) if not it.get("error")]
    s1_model = str(report.get("s1_model") or "local").removeprefix("openai/")
    s2_model = str(report.get("s2_model") or "claude-opus-5-5")
    dec_model = str(report.get("decision_model") or "decision-1")

    events: list[dict[str, Any]] = []
    base_ts = int(time.time()) - max(1, len(items)) * 10
    for idx, item in enumerate(items):
        task_id = str(item.get("task") or f"task-{idx + 1}")
        s1 = item.get("system1") or {}
        s2 = item.get("system2") or {}
        post = item.get("post_eval") or {}

        tokens_out = int(s1.get("tokens_out") or 0)
        exit_status = str(s1.get("exit_status") or "Submitted")
        s1_secs = float(s1.get("seconds") or 0.0)
        s2_secs = float(s2.get("seconds") or 0.0)
        patch_chars = int(s1.get("patch_chars") or 0)

        # The benchmark's agent (mini-swe-agent) reports a finished run as "Submitted".
        attempt = AgentAttempt(
            diff="x" if patch_chars > 0 else "",
            completed=exit_status == "Submitted",
            exit_status=exit_status,
            tokens_out=tokens_out,
        )
        rule = rule_escalation(attempt, max_system1_output_tokens=max_tokens)
        if rule is not None and rule[0] == "unfinished":
            p_fails = 1.0
            reason = f"auto-escalate: System 1 {exit_status} (patch_chars={patch_chars})"
            dec_in = 0
        elif rule is not None:
            p_fails = 1.0
            reason = f"auto-escalate: output tokens ({tokens_out}) > cap ({max_tokens})"
            dec_in = 0
        else:
            p_fails = float(post.get("p_fails") or 0.0)
            p_s2_val = float(post.get("p_system2") or p_fails)
            cmp_op = ">=" if p_fails >= threshold else "<"
            reason = f"p_fails={p_fails:.2f} {cmp_op} {threshold:.2f} (p_s2={p_s2_val:.2f})"
            dec_in = int(((post.get("usage") or {}).get("input_tokens")) or 0)

        should_escalate = rule is not None or p_fails >= threshold
        decision_usd = (dec_in * 0.042) / 1_000_000.0
        baseline_usd = float(s2.get("usd") or 0.0)
        s2_usd = baseline_usd if should_escalate else 0.0
        resolved = bool(s2.get("resolved")) if should_escalate else bool(s1.get("resolved"))
        ts = datetime.fromtimestamp(base_ts + idx * 10, tz=UTC).isoformat()

        common = {
            "goal": task_id,
            "escalate_threshold": threshold,
            "max_system1_output_tokens": max_tokens,
        }
        events.append(
            {
                "ts": ts,
                "session_id": "replay",
                "event_type": "orchestrator_s1_start",
                "summary": f"Starting {task_id} on {s1_model}",
                "payload": common,
            }
        )
        events.append(
            {
                "ts": ts,
                "session_id": "replay",
                "event_type": "orchestrator_gate_start",
                "summary": f"Scoring {task_id} at gate",
                "payload": {
                    **common,
                    "tokens_out": tokens_out,
                    "s1_seconds": s1_secs,
                    "exit_status": exit_status,
                },
            }
        )
        if should_escalate:
            events.append(
                {
                    "ts": ts,
                    "session_id": "replay",
                    "event_type": "orchestrator_escalate",
                    "summary": f"Escalating {task_id}: {reason}",
                    "payload": {
                        **common,
                        "p_fails": p_fails,
                        "p_system2": float(post.get("p_system2") or p_fails),
                        "exit_status": exit_status,
                        "tokens_out": tokens_out,
                        "reason": reason,
                    },
                }
            )
            events.append(
                {
                    "ts": ts,
                    "session_id": "replay",
                    "event_type": "orchestrator_s2_start",
                    "summary": f"Running {task_id} on {s2_model}",
                    "payload": {
                        **common,
                        "escalated": True,
                        "p_fails": p_fails,
                        "reason": reason,
                    },
                }
            )
        else:
            events.append(
                {
                    "ts": ts,
                    "session_id": "replay",
                    "event_type": "orchestrator_accept_s1",
                    "summary": f"Accepted {task_id} on {s1_model} (p_fails={p_fails:.2f})",
                    "payload": {
                        **common,
                        "p_fails": p_fails,
                        "p_system2": float(post.get("p_system2") or p_fails),
                        "exit_status": exit_status,
                        "tokens_out": tokens_out,
                        "reason": reason,
                    },
                }
            )
        events.append(
            {
                "ts": ts,
                "session_id": "replay",
                "event_type": "orchestrator_task_done",
                "summary": f"Done {task_id}",
                "payload": {
                    **common,
                    "selected_system": "system2" if should_escalate else "system1",
                    "escalated": should_escalate,
                    "p_fails": p_fails,
                    "p_system2": float(post.get("p_system2") or p_fails),
                    "tokens_out": tokens_out,
                    "s1_seconds": s1_secs,
                    "s2_seconds": s2_secs if should_escalate else 0.0,
                    "decision_seconds": float(post.get("seconds") or 0.0),
                    "s2_usd": s2_usd,
                    "decision_usd": decision_usd,
                    "baseline_s2_usd": baseline_usd,
                    "resolved": resolved,
                    "reason": reason,
                    "exit_status": exit_status,
                },
            }
        )

    meta = {
        "s1_label": f"{s1_model} ($0.00)",
        "s2_label": s2_model,
        "decision_label": dec_model,
        "total_tasks": len(items),
        "threshold": threshold,
        "max_tokens": max_tokens,
    }
    return meta, events


def _score_bar(value: float | None, width: int, *, utf8: bool) -> Text:
    fill = "\u2588" if utf8 else "#"
    empty = "\u2591" if utf8 else "-"
    if value is None:
        return Text(f"{empty * width}  -- ", style="dim")
    ratio = _clamp_01(value)
    filled = int(round(ratio * width))
    color = "green" if ratio < 0.45 else ("yellow" if ratio < 0.60 else "bold red")
    txt = Text()
    txt.append(fill * filled, style=color)
    txt.append(empty * (width - filled), style="dim")
    txt.append(f" {value:.2f}", style=color)
    return txt


def _chamber_art(
    *,
    title: str,
    caption: str,
    active: bool,
    accent: str,
    tick: int,
    utf8: bool,
) -> Panel:
    if utf8:
        heavy = "\u2588\u2593\u2592\u2591"
        heavy_r = "\u2591\u2592\u2593\u2588"
        nodes_on = ["\u25c6", "\u25cf", "\u25cb", "\u25c7", "\u2022"]
        nodes_off = "\u00b7"
    else:
        heavy = "#=+."
        heavy_r = ".+=#"
        nodes_on = ["*", "o", "+", ".", "o"]
        nodes_off = "."

    lines: list[Align] = []
    for row in range(3):
        line = Text()
        if active:
            line.append(heavy + "  ", style=f"bold {accent}")
            for col in range(5):
                sym = nodes_on[(row + col + tick) % len(nodes_on)]
                sym_style = f"bold {accent}" if (row + col + tick) % 2 == 0 else "bold white"
                line.append(sym + " ", style=sym_style)
            line.append(" " + heavy_r, style=f"bold {accent}")
        else:
            dim_edge = "\u2591\u2591  " if utf8 else "..  "
            dim_edge_r = "  \u2591\u2591" if utf8 else "  .."
            line.append(dim_edge, style=f"dim {accent}")
            line.append(" ".join([nodes_off] * 5) + " ", style="dim")
            line.append(dim_edge_r, style=f"dim {accent}")
        lines.append(Align.center(line))

    cap = Text(caption[:28], style=f"{accent}" if active else "dim")
    body = Group(*lines, Align.center(cap))
    border = f"bold {accent}" if active else "dim"
    return Panel(
        body,
        title=f"[bold {accent}]{title}[/]" if active else f"[dim]{title}[/]",
        box=box.ROUNDED,
        border_style=border,
        padding=(0, 1),
    )


def render_monitor(state: MonitorState, *, max_rows: int = 12, utf8: bool | None = None) -> Group:
    """Render the s2gate dashboard as a Rich Group."""
    use_utf8 = _supports_utf8() if utf8 is None else utf8
    dot = "\u25cf" if use_utf8 else "*"
    arrow = "\u2192" if use_utf8 else "->"
    check = "\u2713" if use_utf8 else "OK"

    # 1. Header bar
    cap_str = f"{state.max_system1_output_tokens}" if state.max_system1_output_tokens > 0 else "off"
    header = Text()
    header.append(f"s2gate v{__version__}", style="bold cyan")
    header.append("  |  ", style="dim")
    header.append(f"cutoff={state.escalate_threshold:.2f}", style="white")
    header.append("  |  ", style="dim")
    header.append(f"cap={cap_str}", style="white")
    header.append("  |  ", style="dim")
    if state.mode == "REPLAY":
        total = state.expected_total or state.tasks_total
        header.append(f"{dot} REPLAY ({state.tasks_total}/{total})", style="bold magenta")
    else:
        also_running = f" ({state.running} running)" if state.running > 1 else ""
        header.append(f"{dot} LIVE{also_running}", style="bold green")

    header_panel = Panel(
        Align.center(header),
        box=box.ROUNDED,
        border_style="bright_blue",
        padding=(0, 1),
    )

    # 2. Hero System 1 -> Gate -> System 2 flow
    s1_active = state.phase in {"s1_working", "accepted"}
    s2_active = state.phase in {"s2_working", "escalated"}
    s1_title = (
        "SYSTEM 1 \u00b7 WORKING"
        if state.phase == "s1_working"
        else ("SYSTEM 1 \u00b7 ACCEPTED" if state.phase == "accepted" else "SYSTEM 1 \u00b7 LOCAL")
    )
    s2_title = (
        "SYSTEM 2 \u00b7 ACTIVE"
        if state.phase == "s2_working"
        else ("SYSTEM 2 \u00b7 ESCALATED" if state.phase == "escalated" else "SYSTEM 2 \u00b7 STANDBY")
    )

    left_panel = _chamber_art(
        title=s1_title,
        caption=state.s1_label,
        active=s1_active,
        accent="yellow",
        tick=state.tick,
        utf8=use_utf8,
    )
    right_panel = _chamber_art(
        title=s2_title,
        caption=state.s2_label,
        active=s2_active,
        accent="cyan",
        tick=state.tick,
        utf8=use_utf8,
    )

    if state.phase == "s1_working":
        verdict_txt = Text("LOCAL RUNNING", style="bold yellow")
        left_wire = Text("\u2501\u2501\u2501\u25ba", style="bold yellow") if use_utf8 else Text("--->", style="bold yellow")
        right_wire = Text(" \u00b7 \u00b7 \u00b7 ", style="dim") if use_utf8 else Text(" . . . ", style="dim")
    elif state.phase == "gate_scoring":
        verdict_txt = Text("SCORING...", style="bold bright_yellow")
        left_wire = Text("\u2501\u2501\u2501\u25ba", style="bold yellow") if use_utf8 else Text("--->", style="bold yellow")
        right_wire = Text(" . . . ", style="dim")
    elif state.phase == "accepted":
        verdict_txt = Text(f"ACCEPTED {check}", style="bold green")
        left_wire = Text("\u2501\u2501\u2501\u25ba", style="green") if use_utf8 else Text("--->", style="green")
        right_wire = Text(" \u00b7 \u00b7 \u00b7 ", style="dim") if use_utf8 else Text(" . . . ", style="dim")
    elif state.phase in {"s2_working", "escalated"}:
        verdict_txt = Text(f"ESCALATE {arrow} S2", style="bold red")
        left_wire = Text("\u2501\u2501\u2501\u25ba", style="yellow") if use_utf8 else Text("--->", style="yellow")
        right_wire = Text("\u2501\u25cf\u2501\u25ba", style="bold cyan") if use_utf8 else Text("-*->", style="bold cyan")
    else:
        verdict_txt = Text("READY", style="dim cyan")
        left_wire = Text("\u2500\u2500\u2500", style="dim") if use_utf8 else Text("---", style="dim")
        right_wire = Text("\u2500\u2500\u2500", style="dim") if use_utf8 else Text("---", style="dim")

    gate_inner = Group(
        Align.center(verdict_txt),
        Align.center(_score_bar(state.last_p_fails, 10, utf8=use_utf8)),
        Align.center(Text(f"{state.decision_label}  (>= {state.escalate_threshold:.2f})", style="dim")),
    )
    gate_box = Panel(
        gate_inner,
        title="[bold white]S2GATE[/]",
        box=box.ROUNDED,
        border_style="yellow" if state.phase == "gate_scoring" else ("cyan" if s2_active else "green" if state.phase == "accepted" else "dim"),
        padding=(0, 1),
    )

    bridge_row = Table.grid(expand=True)
    bridge_row.add_column(justify="center", ratio=1)
    bridge_row.add_column(justify="center", ratio=4)
    bridge_row.add_column(justify="center", ratio=1)
    bridge_row.add_row(Align.center(left_wire, vertical="middle"), gate_box, Align.center(right_wire, vertical="middle"))

    hero_grid = Table.grid(expand=True)
    hero_grid.add_column(ratio=4)
    hero_grid.add_column(ratio=4)
    hero_grid.add_column(ratio=4)
    hero_grid.add_row(left_panel, bridge_row, right_panel)

    status_line = Text()
    if state.phase == "idle":
        status_line.append(f"{dot} READY: ", style="bold cyan")
        status_line.append(f"Watching {state.source_label or 'orchestrator stream'}", style="white")
    elif state.phase == "s1_working":
        status_line.append(f"{dot} SYSTEM 1: ", style="bold yellow")
        status_line.append(state.active_goal or "running task...", style="white")
    elif state.phase == "gate_scoring":
        status_line.append(f"{dot} S2GATE: ", style="bold bright_yellow")
        status_line.append(
            f"Evaluating {state.active_goal or 'attempt'} ({state.last_tokens_out} tok out)",
            style="white",
        )
    elif state.phase == "accepted":
        status_line.append(f"{dot} KEPT LOCAL: ", style="bold green")
        status_line.append(f"{state.active_goal} ({state.last_reason})", style="white")
    else:
        status_line.append(f"{dot} SYSTEM 2: ", style="bold cyan")
        status_line.append(f"{state.active_goal} ({state.last_reason})", style="white")

    hero_panel = Panel(
        Group(hero_grid, Text(""), status_line),
        box=box.ROUNDED,
        border_style="bright_blue",
        padding=(0, 1),
    )

    # 3. Middle 3-column summary cards
    goal_disp = (state.active_goal[:44] + "...") if len(state.active_goal) > 47 else (state.active_goal or "Waiting for task...")
    active_txt = Text()
    active_txt.append("Task: ", style="dim")
    active_txt.append(goal_disp + "\n", style="bold white")
    active_txt.append("Stage: ", style="dim")
    active_txt.append(state.phase + "\n", style="yellow")
    active_txt.append("Local out: ", style="dim")
    active_txt.append(f"{state.last_tokens_out:,} tok", style="white")
    if state.last_exit_status:
        active_txt.append(f" ({state.last_exit_status})", style="dim")
    active_card = Panel(
        active_txt,
        title="[yellow]Active Task[/]",
        box=box.ROUNDED,
        border_style="yellow",
        padding=(0, 1),
    )

    gate_txt = Text()
    gate_txt.append("p_fails: ", style="dim")
    gate_txt.append_text(_score_bar(state.last_p_fails, 10, utf8=use_utf8))
    gate_txt.append("\nReason: ", style="dim")
    reason_disp = (state.last_reason[:56] + "...") if len(state.last_reason) > 59 else (state.last_reason or "No decision yet")
    gate_txt.append(reason_disp, style="white")
    gate_card = Panel(
        gate_txt,
        title="[cyan]Last Gate Decision[/]",
        box=box.ROUNDED,
        border_style="cyan",
        padding=(0, 1),
    )

    local_pct = (state.s1_kept / state.tasks_total * 100.0) if state.tasks_total else 0.0
    total_spend = state.cloud_usd + state.decision_usd
    econ_txt = Text()
    econ_txt.append(f"Tasks: {state.tasks_total}", style="bold white")
    econ_txt.append(f"  |  Kept local: {state.s1_kept} ({local_pct:.0f}%)", style="green")
    econ_txt.append(f"\nEscalated: {state.escalated}", style="yellow")
    econ_txt.append(f"  |  Cloud spent: ${total_spend:.2f}", style="cyan")
    if state.baseline_s2_usd is not None and state.baseline_s2_usd > 0:
        saved_usd = state.baseline_s2_usd - total_spend
        saved_pct = (saved_usd / state.baseline_s2_usd) * 100.0
        econ_txt.append(f"\nSaved: ${saved_usd:.2f} ({saved_pct:.1f}%)", style="bold green")
    if state.resolved_count is not None and state.tasks_total > 0:
        econ_txt.append(f"  |  Solved: {state.resolved_count}/{state.tasks_total}", style="white")
    if state.aborted_early > 0 or state.check_failures > 0 or state.retries_run > 0:
        parts = []
        if state.aborted_early > 0:
            parts.append(f"Aborted early: {state.aborted_early}")
        if state.check_failures > 0:
            parts.append(f"Check fails: {state.check_failures}")
        if state.retries_run > 0:
            retry_lbl = f"Retries: {state.retries_run}"
            if state.pairwise_runs > 0:
                retry_lbl += f" (pairwise: {state.pairwise_runs})"
            parts.append(retry_lbl)
        econ_txt.append("\n" + "  |  ".join(parts), style="yellow")
    econ_card = Panel(
        econ_txt,
        title="[magenta]Session Economics[/]",
        box=box.ROUNDED,
        border_style="magenta",
        padding=(0, 1),
    )

    cards_row = Table.grid(expand=True)
    cards_row.add_column(ratio=1)
    cards_row.add_column(ratio=1)
    cards_row.add_column(ratio=1)
    cards_row.add_row(active_card, gate_card, econ_card)

    # 4. Bottom Live Routing Log
    log_table = Table(
        box=None,
        expand=True,
        show_edge=False,
        pad_edge=False,
        header_style="bold dim",
    )
    log_table.add_column("#", justify="right", no_wrap=True, style="dim")
    log_table.add_column("Time", no_wrap=True, style="dim")
    log_table.add_column("Route", no_wrap=True)
    log_table.add_column("p_fails", no_wrap=True)
    log_table.add_column("Tokens", justify="right", no_wrap=True)
    log_table.add_column("Cloud $", justify="right", no_wrap=True)
    log_table.add_column("Task", overflow="ellipsis", no_wrap=True, ratio=1)

    recent = list(reversed(state.log[-max_rows:]))
    if not recent:
        log_table.add_row("-", "--:--:--", "-", Text("waiting...", style="dim"), "-", "$0.00", state.source_label or "No events yet")
    else:
        for entry in recent:
            if entry.route == "s1":
                route_txt = Text(f"S1 {check}", style="bold green")
            else:
                route_txt = Text(f"S1 {arrow} S2", style="bold cyan")
            task_txt = Text(entry.task, style="white")
            if entry.resolved is True:
                task_txt.append("  [pass]", style="green")
            elif entry.resolved is False:
                task_txt.append("  [fail]", style="red")
            log_table.add_row(
                str(entry.index),
                entry.ts_short,
                route_txt,
                _score_bar(entry.p_fails, 8, utf8=use_utf8),
                f"{entry.tokens_out:,}",
                f"${entry.cloud_usd:.2f}",
                task_txt,
            )

    log_panel = Panel(
        log_table,
        title="[bold white]Live Routing Log[/]",
        box=box.ROUNDED,
        border_style="blue",
        padding=(0, 1),
    )

    footer = Align.center(
        Text(
            f"{state.tasks_total} total tasks  \u00b7  showing latest {min(len(state.log), max_rows)}  \u00b7  Ctrl+C to exit"
            if use_utf8
            else f"{state.tasks_total} total tasks | showing latest {min(len(state.log), max_rows)} | Ctrl+C to exit",
            style="dim",
        )
    )

    return Group(header_panel, hero_panel, cards_row, log_panel, footer)


def run_live_monitor(
    log_path: Path,
    *,
    once: bool = False,
    refresh_hz: float = 6.0,
    console: Console | None = None,
) -> MonitorState:
    """Tail a JSONL orchestrator event log and display the live dashboard."""
    out_console = console or Console()
    use_utf8 = _supports_utf8(out_console)
    state = MonitorState(source_label=str(log_path), mode="LIVE")
    offset = 0

    def _drain_new_lines() -> None:
        nonlocal offset
        if not log_path.is_file():
            return
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(offset)
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict):
                    state.apply_event(ev)
            offset = fh.tell()

    _drain_new_lines()
    if once:
        state.flush_pending()
        out_console.print(render_monitor(state, utf8=use_utf8))
        return state

    interval = max(0.05, 1.0 / refresh_hz)
    try:
        with Live(
            render_monitor(state, utf8=use_utf8),
            console=out_console,
            refresh_per_second=refresh_hz,
            screen=True,
        ) as live:
            while True:
                _drain_new_lines()
                live.update(render_monitor(state, utf8=use_utf8))
                time.sleep(interval)
    except KeyboardInterrupt:
        state.flush_pending()
    return state


def run_replay_monitor(
    report_path: Path,
    *,
    threshold: float = 0.60,
    max_tokens: int = 0,
    speed: float = 0.25,
    once: bool = False,
    console: Console | None = None,
) -> MonitorState:
    """Replay a saved benchmark JSON report through the monitor UI."""
    out_console = console or Console()
    use_utf8 = _supports_utf8(out_console)
    meta, events = load_replay_events(report_path, threshold=threshold, max_tokens=max_tokens)
    state = MonitorState(
        source_label=str(report_path),
        mode="REPLAY",
        escalate_threshold=threshold,
        max_system1_output_tokens=max_tokens,
        s1_label=meta["s1_label"],
        s2_label=meta["s2_label"],
        decision_label=meta["decision_label"],
        expected_total=meta["total_tasks"],
    )

    if once or speed <= 0:
        for ev in events:
            state.apply_event(ev)
        state.flush_pending()
        out_console.print(render_monitor(state, utf8=use_utf8))
        return state

    try:
        with Live(
            render_monitor(state, utf8=use_utf8),
            console=out_console,
            refresh_per_second=max(4.0, 1.0 / max(0.05, speed)),
            screen=True,
        ) as live:
            for ev in events:
                state.apply_event(ev)
                live.update(render_monitor(state, utf8=use_utf8))
                time.sleep(speed)
            state.flush_pending()
            live.update(render_monitor(state, utf8=use_utf8))
            time.sleep(max(1.0, speed * 4))
    except KeyboardInterrupt:
        state.flush_pending()
    return state
