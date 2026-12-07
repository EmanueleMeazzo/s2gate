"""Offline $0 replay analysis of mid-run live abort savings on saved trajectories.

Simulates terminating System 1 the moment its running session exceeds an output-token cap,
wall-clock cap, or step cap, using per-turn timestamps and token counts saved in
``*.artifacts/<task>/s1-session.json`` alongside a ``benchmark_orchestrator.py`` report.

usage:
  python evals/analyze_abort.py \\
      --report evals/results/orchestrator-qwen4-pro136.json \\
      --artifacts path/to/pro-qwen4.artifacts \\
      --output out/abort.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _is_s1_submitted(s1: dict[str, Any]) -> bool:
    return str(s1.get("exit_status") or "") == "Submitted" and int(s1.get("patch_chars") or 0) > 0


def _resolve_session_path(task: str, session_dirs: Sequence[Path]) -> Path | None:
    """Resolve `s1-session.json` for `task`, giving later artifact directories precedence."""
    for art_dir in reversed(session_dirs):
        candidate = art_dir / task / "s1-session.json"
        if candidate.is_file():
            return candidate
    return None


def _parse_session_timeline(session_path: Path) -> dict[str, Any]:
    msgs = json.loads(session_path.read_text(encoding="utf-8"))
    t0: float | None = None
    t_last: float | None = None
    cum_tokens = 0
    step = 0
    events: list[tuple[int, int, float | None]] = []

    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        extra = msg.get("extra")
        extra = extra if isinstance(extra, dict) else {}
        ts_raw = extra.get("timestamp")
        ts = float(ts_raw) if isinstance(ts_raw, (int, float)) else None
        if ts is not None:
            if t0 is None:
                t0 = ts
            t_last = ts
        if msg.get("role") == "assistant":
            step += 1
            resp = extra.get("response")
            resp = resp if isinstance(resp, dict) else {}
            usage = resp.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            cum_tokens += int(usage.get("completion_tokens") or 0)
            events.append((step, cum_tokens, ts))

    return {"t0": t0, "t_last": t_last, "events": events}


def _fraction_elapsed(t0: float | None, t_last: float | None, t_abort: float | None) -> float:
    if t0 is None or t_last is None or t_abort is None or t_last <= t0:
        return 1.0
    return max(0.0, min(1.0, (t_abort - t0) / (t_last - t0)))


def analyze_token_abort(
    items: Sequence[dict[str, Any]],
    session_dirs: Sequence[Path],
    *,
    caps: Sequence[int] = (2500, 3500, 4500, 6000, 8000),
) -> list[dict[str, Any]]:
    """Simulate mid-run token-cap aborts over saved trajectories."""
    valid = [it for it in items if not it.get("error")]
    n = len(valid)
    baseline_s1_sec = sum(float((it.get("system1") or {}).get("seconds") or 0.0) for it in valid)
    baseline_s2_usd = sum(float((it.get("system2") or {}).get("usd") or 0.0) for it in valid)
    s2_ceiling = sum(1 for it in valid if (it.get("system2") or {}).get("resolved"))

    timelines: dict[str, dict[str, Any] | None] = {}
    for it in valid:
        task = str(it.get("task") or "")
        sess = _resolve_session_path(task, session_dirs)
        timelines[task] = _parse_session_timeline(sess) if sess is not None else None

    rows: list[dict[str, Any]] = []
    for cap in caps:
        eff_s1_sec = 0.0
        aborted = 0
        aborted_unfin = 0
        aborted_fail_sub = 0
        aborted_pass_sub = 0
        escalated = 0
        solved = 0
        cloud_usd = 0.0
        missing = 0

        for it in valid:
            task = str(it.get("task") or "")
            s1 = it.get("system1") or {}
            s2 = it.get("system2") or {}
            secs = float(s1.get("seconds") or 0.0)
            submitted = _is_s1_submitted(s1)
            tl = timelines.get(task)
            t_abort: float | None = None
            crossed = False
            if tl is None:
                missing += 1
            else:
                for _step, cum_tok, ts in tl["events"]:
                    if cum_tok > cap:
                        crossed = True
                        t_abort = ts
                        break

            if crossed and tl is not None:
                frac = _fraction_elapsed(tl["t0"], tl["t_last"], t_abort)
                eff_s1_sec += secs * frac
                aborted += 1
                if not submitted:
                    aborted_unfin += 1
                elif s1.get("resolved"):
                    aborted_pass_sub += 1
                else:
                    aborted_fail_sub += 1
            else:
                eff_s1_sec += secs

            use_s2 = (not submitted) or crossed or (int(s1.get("tokens_out") or 0) > cap)
            if use_s2:
                escalated += 1
                cloud_usd += float(s2.get("usd") or 0.0)
            solved += 1 if (s2.get("resolved") if use_s2 else s1.get("resolved")) else 0

        saved_s1_sec = baseline_s1_sec - eff_s1_sec
        rows.append(
            {
                "max_output_tokens": int(cap),
                "tasks": n,
                "aborted": aborted,
                "escalated": escalated,
                "solved": solved,
                "s2_ceiling": s2_ceiling,
                "cloud_usd": round(cloud_usd, 4),
                "cloud_saved_pct": round((1.0 - cloud_usd / baseline_s2_usd) * 100.0, 2)
                if baseline_s2_usd > 0
                else 0.0,
                "s1_minutes_baseline": round(baseline_s1_sec / 60.0, 2),
                "s1_minutes_with_abort": round(eff_s1_sec / 60.0, 2),
                "s1_time_saved_minutes": round(saved_s1_sec / 60.0, 2),
                "s1_time_saved_pct": round(saved_s1_sec / baseline_s1_sec * 100.0, 2)
                if baseline_s1_sec > 0
                else 0.0,
                "aborted_unfinished": aborted_unfin,
                "aborted_failed_submitted": aborted_fail_sub,
                "aborted_passed_submitted": aborted_pass_sub,
                "missing_sessions": missing,
            }
        )
    return rows


def analyze_time_abort(
    items: Sequence[dict[str, Any]],
    *,
    caps_seconds: Sequence[int] = (120, 180, 240, 300, 360),
) -> list[dict[str, Any]]:
    """Simulate hard System 1 wall-clock caps directly from per-task `system1.seconds`."""
    valid = [it for it in items if not it.get("error")]
    n = len(valid)
    baseline_s1_sec = sum(float((it.get("system1") or {}).get("seconds") or 0.0) for it in valid)
    baseline_s2_usd = sum(float((it.get("system2") or {}).get("usd") or 0.0) for it in valid)
    s2_ceiling = sum(1 for it in valid if (it.get("system2") or {}).get("resolved"))

    rows: list[dict[str, Any]] = []
    for cap_s in caps_seconds:
        eff_s1_sec = 0.0
        aborted = 0
        aborted_unfin = 0
        aborted_fail_sub = 0
        aborted_pass_sub = 0
        escalated = 0
        solved = 0
        cloud_usd = 0.0

        for it in valid:
            s1 = it.get("system1") or {}
            s2 = it.get("system2") or {}
            secs = float(s1.get("seconds") or 0.0)
            submitted = _is_s1_submitted(s1)
            timed_out = secs > cap_s
            if timed_out:
                eff_s1_sec += float(cap_s)
                aborted += 1
                if not submitted:
                    aborted_unfin += 1
                elif s1.get("resolved"):
                    aborted_pass_sub += 1
                else:
                    aborted_fail_sub += 1
            else:
                eff_s1_sec += secs

            use_s2 = (not submitted) or timed_out
            if use_s2:
                escalated += 1
                cloud_usd += float(s2.get("usd") or 0.0)
            solved += 1 if (s2.get("resolved") if use_s2 else s1.get("resolved")) else 0

        saved_s1_sec = baseline_s1_sec - eff_s1_sec
        rows.append(
            {
                "max_seconds": int(cap_s),
                "tasks": n,
                "aborted": aborted,
                "escalated": escalated,
                "solved": solved,
                "s2_ceiling": s2_ceiling,
                "cloud_usd": round(cloud_usd, 4),
                "cloud_saved_pct": round((1.0 - cloud_usd / baseline_s2_usd) * 100.0, 2)
                if baseline_s2_usd > 0
                else 0.0,
                "s1_minutes_baseline": round(baseline_s1_sec / 60.0, 2),
                "s1_minutes_with_abort": round(eff_s1_sec / 60.0, 2),
                "s1_time_saved_minutes": round(saved_s1_sec / 60.0, 2),
                "s1_time_saved_pct": round(saved_s1_sec / baseline_s1_sec * 100.0, 2)
                if baseline_s1_sec > 0
                else 0.0,
                "aborted_unfinished": aborted_unfin,
                "aborted_failed_submitted": aborted_fail_sub,
                "aborted_passed_submitted": aborted_pass_sub,
            }
        )
    return rows


def analyze_step_abort(
    items: Sequence[dict[str, Any]],
    session_dirs: Sequence[Path],
    *,
    caps_steps: Sequence[int] = (15, 20, 25, 30, 40),
) -> list[dict[str, Any]]:
    """Simulate mid-run step-cap aborts over saved trajectories."""
    valid = [it for it in items if not it.get("error")]
    n = len(valid)
    baseline_s1_sec = sum(float((it.get("system1") or {}).get("seconds") or 0.0) for it in valid)
    baseline_s2_usd = sum(float((it.get("system2") or {}).get("usd") or 0.0) for it in valid)
    s2_ceiling = sum(1 for it in valid if (it.get("system2") or {}).get("resolved"))

    timelines: dict[str, dict[str, Any] | None] = {}
    for it in valid:
        task = str(it.get("task") or "")
        sess = _resolve_session_path(task, session_dirs)
        timelines[task] = _parse_session_timeline(sess) if sess is not None else None

    rows: list[dict[str, Any]] = []
    for cap in caps_steps:
        eff_s1_sec = 0.0
        aborted = 0
        escalated = 0
        solved = 0
        cloud_usd = 0.0
        missing = 0

        for it in valid:
            task = str(it.get("task") or "")
            s1 = it.get("system1") or {}
            s2 = it.get("system2") or {}
            secs = float(s1.get("seconds") or 0.0)
            submitted = _is_s1_submitted(s1)
            tl = timelines.get(task)
            t_abort: float | None = None
            crossed = False
            if tl is None:
                missing += 1
            else:
                for step, _cum_tok, ts in tl["events"]:
                    if step > cap:
                        crossed = True
                        t_abort = ts
                        break
            if crossed and tl is not None:
                eff_s1_sec += secs * _fraction_elapsed(tl["t0"], tl["t_last"], t_abort)
                aborted += 1
            else:
                eff_s1_sec += secs

            use_s2 = (not submitted) or crossed or (int(s1.get("calls") or 0) > cap)
            if use_s2:
                escalated += 1
                cloud_usd += float(s2.get("usd") or 0.0)
            solved += 1 if (s2.get("resolved") if use_s2 else s1.get("resolved")) else 0

        saved_s1_sec = baseline_s1_sec - eff_s1_sec
        rows.append(
            {
                "max_steps": int(cap),
                "tasks": n,
                "aborted": aborted,
                "escalated": escalated,
                "solved": solved,
                "s2_ceiling": s2_ceiling,
                "cloud_usd": round(cloud_usd, 4),
                "cloud_saved_pct": round((1.0 - cloud_usd / baseline_s2_usd) * 100.0, 2)
                if baseline_s2_usd > 0
                else 0.0,
                "s1_minutes_baseline": round(baseline_s1_sec / 60.0, 2),
                "s1_minutes_with_abort": round(eff_s1_sec / 60.0, 2),
                "s1_time_saved_minutes": round(saved_s1_sec / 60.0, 2),
                "s1_time_saved_pct": round(saved_s1_sec / baseline_s1_sec * 100.0, 2)
                if baseline_s1_sec > 0
                else 0.0,
                "missing_sessions": missing,
            }
        )
    return rows


def analyze_report(
    report_path: Path,
    artifact_dirs: Sequence[Path],
    *,
    token_caps: Sequence[int] = (2500, 3500, 4500, 6000, 8000),
    time_caps_seconds: Sequence[int] = (120, 180, 240, 300, 360),
    step_caps: Sequence[int] = (15, 20, 25, 30, 40),
) -> dict[str, Any]:
    """Compute token, wall-clock, and step abort replays for one benchmark report."""
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    items = [it for it in (rep.get("items") or []) if not it.get("error")]
    return {
        "report": report_path.name,
        "s1_model": rep.get("s1_model"),
        "s2_model": rep.get("s2_model"),
        "tasks": len(items),
        "s1_only_resolved": sum(1 for it in items if (it.get("system1") or {}).get("resolved")),
        "s2_only_resolved": sum(1 for it in items if (it.get("system2") or {}).get("resolved")),
        "s2_only_usd": round(sum(float((it.get("system2") or {}).get("usd") or 0.0) for it in items), 4),
        "s1_minutes_total": round(
            sum(float((it.get("system1") or {}).get("seconds") or 0.0) for it in items) / 60.0, 2
        ),
        "token_cap_abort": analyze_token_abort(items, artifact_dirs, caps=token_caps),
        "time_cap_abort": analyze_time_abort(items, caps_seconds=time_caps_seconds),
        "step_cap_abort": analyze_step_abort(items, artifact_dirs, caps_steps=step_caps),
    }


def _parse_batch_spec(raw: str) -> tuple[str, Path, list[Path]]:
    # Format: label=report.json|art_dir1|art_dir2
    if "=" not in raw:
        raise ValueError(f"Expected label=report.json|art_dir in {raw!r}")
    label, rest = raw.split("=", 1)
    parts = [p for p in rest.split("|") if p]
    if not parts:
        raise ValueError(f"Missing report path in {raw!r}")
    return label.strip(), Path(parts[0]), [Path(p) for p in parts[1:]]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Single benchmark JSON report")
    parser.add_argument(
        "--artifacts",
        type=Path,
        action="append",
        default=[],
        help="Artifact folder containing <task>/s1-session.json (repeatable; later overrides earlier)",
    )
    parser.add_argument(
        "--batch",
        action="append",
        default=[],
        help="Multi-report spec label=report.json|art1|art2 (repeatable)",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if args.batch:
        runs: dict[str, Any] = {}
        for spec in args.batch:
            label, rep_path, art_dirs = _parse_batch_spec(spec)
            runs[label] = analyze_report(rep_path, art_dirs)
        payload: dict[str, Any] = {"runs": runs}
    elif args.report is not None:
        payload = analyze_report(args.report, args.artifacts)
    else:
        parser.error("Pass either --report or --batch")
        return 2

    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
