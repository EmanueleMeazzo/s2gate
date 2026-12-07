"""Threshold, token-cap, and wall-clock calibration from saved reports or JSONL event logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from rich.console import Console
from rich.table import Table

from s2gate.orchestrator import RiskMode, compute_risk


def _row_scores(row: dict[str, Any]) -> dict[str, float | None]:
    score_val = row.get("score") if row.get("score") is not None else row.get("score5")
    return {
        "p_fails": float(row["p_fails"]),
        "score": float(score_val) if score_val is not None else None,
    }


def _load_rescore_lookup(
    report_path: Path, rescore_path: Path
) -> dict[str, dict[str, float | None]]:
    data = json.loads(rescore_path.read_text(encoding="utf-8"))
    rows = data.get("items") or []
    exact = {
        str(r["task"]): _row_scores(r)
        for r in rows
        if r.get("report") == report_path.name and r.get("p_fails") is not None
    }
    if exact:
        return exact

    stem_lower = report_path.stem.lower()
    model_hint = ""
    for candidate in ("qwen4", "inkling"):
        if candidate in stem_lower:
            model_hint = candidate
            break
    if model_hint:
        hinted = {
            str(r["task"]): _row_scores(r)
            for r in rows
            if model_hint in str(r.get("report") or "").lower()
            and r.get("p_fails") is not None
        }
        if hinted:
            return hinted

    return {
        str(r["task"]): _row_scores(r)
        for r in rows
        if r.get("p_fails") is not None and "task" in r
    }


def load_calibration_records(
    path: Path, *, rescore_path: Path | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """Load normalized records from a benchmark JSON report or `JsonlEventSink` JSONL log."""
    raw = path.read_text(encoding="utf-8")
    rescore_lookup = _load_rescore_lookup(path, rescore_path) if rescore_path is not None else {}

    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
        records: list[dict[str, Any]] = []
        for idx, it in enumerate(parsed["items"]):
            if not isinstance(it, dict) or it.get("error"):
                continue
            s1 = it.get("system1") or {}
            s2 = it.get("system2") or {}
            post = it.get("post_eval") or {}
            task = str(it.get("task") or f"task-{idx + 1}")
            exit_status = str(s1.get("exit_status") or "Submitted")
            patch_chars = int(s1.get("patch_chars") or 0)
            completed = exit_status == "Submitted" and patch_chars > 0
            rescore_row = rescore_lookup.get(task)
            p_fails = rescore_row["p_fails"] if rescore_row is not None else None
            if p_fails is None and post.get("p_fails") is not None:
                p_fails = float(post["p_fails"])
            score_val = rescore_row["score"] if rescore_row is not None else None
            if score_val is None and post.get("score") is not None:
                score_val = float(post["score"])
            records.append(
                {
                    "task": task,
                    "completed": completed,
                    "p_fails": p_fails,
                    "score": score_val,
                    "tokens_out": int(s1.get("tokens_out") or 0),
                    "s1_seconds": float(s1.get("seconds") or 0.0),
                    "s2_seconds": float(s2.get("seconds") or 0.0),
                    "s1_resolved": (
                        bool(s1["resolved"]) if isinstance(s1.get("resolved"), bool) else None
                    ),
                    "s2_resolved": (
                        bool(s2["resolved"]) if isinstance(s2.get("resolved"), bool) else None
                    ),
                    "s2_usd": float(s2.get("usd") or 0.0),
                }
            )
        return "report", records

    events_records: list[dict[str, Any]] = []
    for idx, line in enumerate(raw.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            ev = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(ev, dict) or ev.get("event_type") != "orchestrator_task_done":
            continue
        payload = ev.get("payload") or {}
        decided_by = str(payload.get("decided_by") or "")
        completed = decided_by not in ("unfinished", "time_cap", "step_cap", "loop_detected")
        base_usd = payload.get("baseline_s2_usd")
        s2_usd = float(base_usd if base_usd is not None else (payload.get("s2_usd") or 0.0))
        resolved_val = payload.get("resolved")
        task_name = str(payload.get("goal") or ev.get("task_id") or f"task-{idx + 1}")
        rescore_row = rescore_lookup.get(task_name)
        p_fails_raw = rescore_row["p_fails"] if rescore_row is not None else payload.get("p_fails")
        score_raw = (
            rescore_row["score"]
            if rescore_row is not None and rescore_row["score"] is not None
            else payload.get("score")
        )
        events_records.append(
            {
                "task": task_name,
                "completed": completed,
                "p_fails": float(p_fails_raw) if p_fails_raw is not None else None,
                "score": float(score_raw) if score_raw is not None else None,
                "tokens_out": int(payload.get("tokens_out") or 0),
                "s1_seconds": float(payload.get("s1_seconds") or 0.0),
                "s2_seconds": float(payload.get("s2_seconds") or 0.0),
                "s1_resolved": None,
                "s2_resolved": bool(resolved_val) if isinstance(resolved_val, bool) else None,
                "s2_usd": s2_usd,
            }
        )
    return "jsonl", events_records


def calibrate_records(
    records: list[dict[str, Any]],
    *,
    target_recall: float = 0.95,
    risk_mode: Literal["p_fails", "score5", "blend", "hybrid", "auto"] = "p_fails",
) -> dict[str, Any]:
    """Sweep risk thresholds, output-token caps, and wall-clock caps over `records`."""
    n = len(records)
    has_labels = n > 0 and all(
        r["s1_resolved"] is not None and r["s2_resolved"] is not None for r in records
    )
    has_scores = n > 0 and any(r.get("score") is not None for r in records)
    r1_total = sum(1 for r in records if r["s1_resolved"]) if has_labels else None
    r2_total = sum(1 for r in records if r["s2_resolved"]) if has_labels else None
    s2_usd_total = round(sum(float(r["s2_usd"]) for r in records), 4)
    s1_sec_total = round(sum(float(r["s1_seconds"]) for r in records), 2)

    def _eval_mask(escalate_flags: list[bool], *, s1_cap_seconds: float = 0.0) -> dict[str, Any]:
        esc_count = sum(1 for f in escalate_flags if f)
        kept = n - esc_count
        cloud_usd = round(
            sum(float(r["s2_usd"]) for r, f in zip(records, escalate_flags, strict=True) if f),
            4,
        )
        saved_pct = (
            round((1.0 - cloud_usd / s2_usd_total) * 100.0, 2) if s2_usd_total > 0 else None
        )
        if s1_cap_seconds > 0.0 and s1_sec_total > 0.0:
            s1_secs = sum(
                min(float(r["s1_seconds"]), s1_cap_seconds) for r in records
            )
            s1_time_saved_pct: float | None = round((1.0 - s1_secs / s1_sec_total) * 100.0, 2)
        else:
            s1_time_saved_pct = None

        row: dict[str, Any] = {
            "kept_local": kept,
            "escalated": esc_count,
            "escalated_pct": round(esc_count / n * 100.0, 1) if n else 0.0,
            "cloud_usd": cloud_usd,
            "saved_pct": saved_pct,
        }
        if s1_time_saved_pct is not None:
            row["s1_time_saved_pct"] = s1_time_saved_pct

        if has_labels and r1_total is not None and r2_total is not None and n > 0:
            solved = sum(
                1
                for r, esc in zip(records, escalate_flags, strict=True)
                if (r["s2_resolved"] if esc else r["s1_resolved"])
            )
            random_exp = ((n - esc_count) / n) * r1_total + (esc_count / n) * r2_total
            row["solved"] = solved
            row["s2_ceiling"] = r2_total
            row["recall_vs_s2"] = round(solved / r2_total, 4) if r2_total > 0 else 1.0
            row["random_expected"] = round(random_exp, 2)
            row["delta_vs_random"] = round(solved - random_exp, 2)
        return row

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]

    def _sweep_mode(mode: RiskMode) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        sweep: list[dict[str, Any]] = []
        for thr in thresholds:
            flags: list[bool] = []
            for r in records:
                if not r["completed"] or r["p_fails"] is None:
                    flags.append(True)
                    continue
                if mode != "p_fails" and r.get("score") is None:
                    flags.append(True)
                    continue
                score_val = float(r["score"]) if r.get("score") is not None else 2.0
                risk_val = compute_risk(
                    float(r["p_fails"]),
                    score_val,
                    risk_mode=mode,
                    tokens_out=int(r.get("tokens_out") or 0),
                )
                flags.append(risk_val >= thr)
            sweep.append({"threshold": thr, **_eval_mask(flags)})

        rec: dict[str, Any] | None = None
        if has_labels and r2_total is not None and sweep:
            target_solves = target_recall * r2_total
            eligible = [row for row in sweep if row["solved"] >= target_solves - 1e-9]
            if eligible:
                rec = min(
                    eligible, key=lambda row: (row["cloud_usd"], -row["solved"], -row["threshold"])
                )
            else:
                rec = max(
                    sweep, key=lambda row: (row["solved"], -row["cloud_usd"], -row["threshold"])
                )
        return sweep, rec

    candidate_modes: list[RiskMode] = ["p_fails"]
    if has_scores:
        candidate_modes.extend(["score5", "blend", "hybrid"])

    sweeps_by_mode: dict[RiskMode, tuple[list[dict[str, Any]], dict[str, Any] | None]] = {
        mode: _sweep_mode(mode) for mode in candidate_modes
    }
    if risk_mode != "auto" and risk_mode not in sweeps_by_mode:
        sweeps_by_mode[risk_mode] = _sweep_mode(risk_mode)

    auto_only = _eval_mask([not r["completed"] for r in records])

    token_caps = [2000, 3000, 4500, 6000, 8000]
    token_cap_sweep = [
        {
            "max_tokens": cap,
            **_eval_mask([(not r["completed"]) or (r["tokens_out"] > cap) for r in records]),
        }
        for cap in token_caps
    ]

    time_caps = [60, 120, 180, 240, 300, 360]
    time_cap_sweep = [
        {
            "max_seconds": cap,
            **_eval_mask(
                [(not r["completed"]) or (float(r["s1_seconds"]) > float(cap)) for r in records],
                s1_cap_seconds=float(cap),
            ),
        }
        for cap in time_caps
    ]

    selected_mode: RiskMode
    if risk_mode == "auto":
        if has_labels and r2_total is not None:
            target_solves = target_recall * r2_total
            mode_order = {"p_fails": 0, "blend": 1, "score5": 2, "hybrid": 3}

            def _mode_rank(mode: RiskMode) -> tuple[int, float, int, int]:
                rec_row = sweeps_by_mode[mode][1]
                assert rec_row is not None
                meets = 0 if rec_row["solved"] >= target_solves - 1e-9 else 1
                return (
                    meets,
                    float(rec_row["cloud_usd"]),
                    -int(rec_row["solved"]),
                    mode_order.get(mode, 9),
                )

            selected_mode = min(candidate_modes, key=_mode_rank)
        else:
            selected_mode = "blend" if has_scores else "p_fails"
    else:
        selected_mode = risk_mode

    threshold_sweep, recommended_threshold = sweeps_by_mode[selected_mode]
    risk_mode_comparison: list[dict[str, Any]] = []
    for mode in candidate_modes:
        sweep, rec_row = sweeps_by_mode[mode]
        ref_row = rec_row
        if ref_row is None and sweep:
            ref_row = next((row for row in sweep if row["threshold"] == 0.50), sweep[len(sweep) // 2])
        if ref_row is not None:
            risk_mode_comparison.append({"risk_mode": mode, **ref_row})

    return {
        "tasks": n,
        "has_labels": has_labels,
        "has_scores": has_scores,
        "requested_risk_mode": risk_mode,
        "selected_risk_mode": selected_mode,
        "target_recall": target_recall,
        "system1_only_resolved": r1_total,
        "system2_only_resolved": r2_total,
        "system2_only_usd": s2_usd_total,
        "system1_minutes": round(s1_sec_total / 60.0, 2),
        "auto_escalate_only": auto_only,
        "risk_mode_comparison": risk_mode_comparison,
        "threshold_sweep": threshold_sweep,
        "token_cap_sweep": token_cap_sweep,
        "time_cap_sweep": time_cap_sweep,
        "recommended_threshold": recommended_threshold,
    }


def render_calibration(summary: dict[str, Any], console: Console) -> None:
    """Render threshold, token-cap, and wall-clock sweeps to `console`."""
    has_labels = bool(summary.get("has_labels"))
    rec = summary.get("recommended_threshold")
    header = (
        f"[bold cyan]Calibration summary[/] ({summary['tasks']} tasks"
        f", total S2 baseline=${summary['system2_only_usd']:.2f}"
    )
    if has_labels:
        header += (
            f", S1={summary['system1_only_resolved']}/{summary['tasks']}"
            f", S2={summary['system2_only_resolved']}/{summary['tasks']}"
        )
    header += ")"
    console.print(header)
    selected_mode = summary.get("selected_risk_mode") or "p_fails"
    if rec is not None:
        saved = f"{rec['saved_pct']:.1f}%" if rec.get("saved_pct") is not None else "--"
        console.print(
            f"[bold green]Recommended[/] (mode={selected_mode}, target recall {summary['target_recall']:.0%}): "
            f"[bold]{rec['threshold']:.2f}[/] -> solved {rec['solved']}/{summary['system2_only_resolved']} "
            f"(Δrand {rec['delta_vs_random']:+.2f}), cloud ${rec['cloud_usd']:.2f} (saved {saved})"
        )

    comparison = summary.get("risk_mode_comparison") or []
    if len(comparison) > 1:
        mode_table = Table(title="Risk Mode Comparison")
        mode_table.add_column("Mode", style="bold")
        mode_table.add_column("Threshold", justify="right")
        mode_table.add_column("Escalated", justify="right")
        if has_labels:
            mode_table.add_column("Solved", justify="right")
        mode_table.add_column("Cloud $", justify="right")
        mode_table.add_column("Saved %", justify="right")
        for row in comparison:
            cells = [
                f"*{row['risk_mode']}" if row["risk_mode"] == selected_mode else str(row["risk_mode"]),
                f"{row['threshold']:.2f}" if row.get("threshold") is not None else "--",
                f"{row['escalated']} ({row['escalated_pct']:.0f}%)",
            ]
            if has_labels:
                cells.append(f"{row['solved']}/{row['s2_ceiling']}")
            cells.append(f"${row['cloud_usd']:.2f}")
            cells.append(f"{row['saved_pct']:.1f}%" if row.get("saved_pct") is not None else "--")
            mode_table.add_row(*cells)
        console.print(mode_table)

    thr_table = Table(title=f"Threshold Sweep (unfinished + risk[{selected_mode}] >= threshold)")
    thr_table.add_column("Threshold", justify="right")
    thr_table.add_column("Kept Local", justify="right")
    thr_table.add_column("Escalated", justify="right")
    if has_labels:
        thr_table.add_column("Solved", justify="right")
        thr_table.add_column("Δ Random", justify="right")
    thr_table.add_column("Cloud $", justify="right")
    thr_table.add_column("Saved %", justify="right")

    for row in summary["threshold_sweep"]:
        cells = [
            f"{row['threshold']:.2f}",
            str(row["kept_local"]),
            f"{row['escalated']} ({row['escalated_pct']:.0f}%)",
        ]
        if has_labels:
            cells.append(f"{row['solved']}/{row['s2_ceiling']}")
            cells.append(f"{row['delta_vs_random']:+.2f}")
        cells.append(f"${row['cloud_usd']:.2f}")
        cells.append(f"{row['saved_pct']:.1f}%" if row.get("saved_pct") is not None else "--")
        thr_table.add_row(*cells)
    console.print(thr_table)

    rules_table = Table(title="Rules-Only Caps (unfinished + token / wall-clock cap)")
    rules_table.add_column("Rule", style="bold")
    rules_table.add_column("Escalated", justify="right")
    if has_labels:
        rules_table.add_column("Solved", justify="right")
    rules_table.add_column("Cloud $", justify="right")
    rules_table.add_column("Cloud Saved", justify="right")
    rules_table.add_column("S1 Time Saved", justify="right")

    auto = summary["auto_escalate_only"]
    auto_cells = [
        "unfinished only",
        f"{auto['escalated']} ({auto['escalated_pct']:.0f}%)",
    ]
    if has_labels:
        auto_cells.append(f"{auto['solved']}/{auto['s2_ceiling']}")
    auto_cells.append(f"${auto['cloud_usd']:.2f}")
    auto_cells.append(f"{auto['saved_pct']:.1f}%" if auto.get("saved_pct") is not None else "--")
    auto_cells.append("--")
    rules_table.add_row(*auto_cells)

    for row in summary["token_cap_sweep"]:
        cells = [
            f"tokens_out > {row['max_tokens']}",
            f"{row['escalated']} ({row['escalated_pct']:.0f}%)",
        ]
        if has_labels:
            cells.append(f"{row['solved']}/{row['s2_ceiling']}")
        cells.append(f"${row['cloud_usd']:.2f}")
        cells.append(f"{row['saved_pct']:.1f}%" if row.get("saved_pct") is not None else "--")
        cells.append("--")
        rules_table.add_row(*cells)

    for row in summary["time_cap_sweep"]:
        cells = [
            f"seconds > {row['max_seconds']}s",
            f"{row['escalated']} ({row['escalated_pct']:.0f}%)",
        ]
        if has_labels:
            cells.append(f"{row['solved']}/{row['s2_ceiling']}")
        cells.append(f"${row['cloud_usd']:.2f}")
        cells.append(f"{row['saved_pct']:.1f}%" if row.get("saved_pct") is not None else "--")
        cells.append(
            f"{row['s1_time_saved_pct']:.1f}%" if row.get("s1_time_saved_pct") is not None else "--"
        )
        rules_table.add_row(*cells)

    console.print(rules_table)
