"""Stratified dev/holdout analysis and per-provider threshold calibration for SWE-bench Pro.

Reads one or more ``benchmark_orchestrator.py`` reports (and optional ``rescore_attempts.py``
outputs via ``--rescore label=path.json``), computes per-repo breakdowns, splits tasks 50/50
deterministically stratified by repository, sweeps thresholds on dev for ``saving_most`` and
``solving_most``, and validates every operating point on holdout against ``auto_escalate_only``
and ``fluency_only``.

usage:
  python evals/analyze_pro.py --report pro-qwen4.json \\
      --rescore d3=rescore-d3.json --rescore luna=rescore-luna.json \\
      --output pro-analysis.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark_orchestrator import (  # noqa: E402
    _is_s1_complete,
    _is_valid_item,
    auroc,
    evaluate_policy,
)

_REPO_RE = re.compile(r"^(?:instance_)?(?P<repo>[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+?)-(?:[0-9a-f]{6,}(?:-v[0-9a-f]+)?|\d+)$")
CANDIDATE_THRESHOLDS: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))


def repo_of(task_id: str) -> str:
    """Extract `<org>__<repo>` from a SWE-bench Pro or SWE-bench Verified task id."""
    match = _REPO_RE.match(task_id)
    if match:
        return match.group("repo")
    stripped = task_id.removeprefix("instance_")
    if "__" in stripped:
        org, rest = stripped.split("__", 1)
        return f"{org}__{rest.split('-', 1)[0]}"
    return stripped.split("-", 1)[0]


def stratified_split(
    tasks: list[str], *, seed: str = "s2gate-pro-split-v1"
) -> tuple[set[str], set[str]]:
    """Deterministically split `tasks` 50/50 into `(dev, holdout)` stratified per repository."""
    by_repo: dict[str, list[str]] = defaultdict(list)
    for task in dict.fromkeys(tasks):
        by_repo[repo_of(task)].append(task)

    dev: set[str] = set()
    holdout: set[str] = set()
    for idx, repo in enumerate(sorted(by_repo)):
        ordered = sorted(
            by_repo[repo],
            key=lambda t: hashlib.sha256(f"{seed}/{t}".encode()).hexdigest(),
        )
        # Alternate rounding direction on odd-sized repos so total split stays balanced.
        cut = (len(ordered) + (idx % 2)) // 2
        dev.update(ordered[:cut])
        holdout.update(ordered[cut:])
    return dev, holdout


def per_repo_summary(valid_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute baseline solve rates, unfinished counts, and overlap per repository."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in valid_items:
        groups[repo_of(item["task"])].append(item)

    summary: dict[str, dict[str, Any]] = {}
    for repo in sorted(groups):
        rows = groups[repo]
        n = len(rows)
        s1_res = sum(bool(it["system1"]["resolved"]) for it in rows)
        s2_res = sum(bool(it["system2"]["resolved"]) for it in rows)
        s1_sub = sum(_is_s1_complete(it["system1"]) for it in rows)
        both = sum(bool(it["system1"]["resolved"]) and bool(it["system2"]["resolved"]) for it in rows)
        s1_only = sum(bool(it["system1"]["resolved"]) and not bool(it["system2"]["resolved"]) for it in rows)
        s2_only = sum(not bool(it["system1"]["resolved"]) and bool(it["system2"]["resolved"]) for it in rows)
        s2_usd = round(sum(float(it["system2"].get("usd", 0.0)) for it in rows), 4)
        summary[repo] = {
            "tasks": n,
            "s1_resolved": s1_res,
            "s1_resolve_rate": round(s1_res / n, 4),
            "s1_submitted": s1_sub,
            "s1_incomplete": n - s1_sub,
            "s2_resolved": s2_res,
            "s2_resolve_rate": round(s2_res / n, 4),
            "s2_usd": s2_usd,
            "both": both,
            "s1_only": s1_only,
            "s2_only": s2_only,
            "neither": n - both - s1_only - s2_only,
        }
    return summary


def _scorer_auroc(items: list[dict[str, Any]]) -> dict[str, float | None]:
    sub = [it for it in items if _is_s1_complete(it["system1"])]
    if not sub:
        return {"submitted": 0, "auroc_s1_fails": None, "auroc_s2_helps": None}
    scores = [float((it.get("post_eval") or {}).get("p_fails", 0.5)) for it in sub]
    s1_fails = [not bool(it["system1"]["resolved"]) for it in sub]
    s2_helps = [not bool(it["system1"]["resolved"]) and bool(it["system2"]["resolved"]) for it in sub]
    return {
        "submitted": len(sub),
        "auroc_s1_fails": auroc(scores, s1_fails),
        "auroc_s2_helps": auroc(scores, s2_helps),
    }


def _apply_rescore(
    valid_items: list[dict[str, Any]],
    report_name: str,
    rescore_rows: list[dict[str, Any]],
    *,
    allow_task_fallback: bool,
) -> tuple[list[dict[str, Any]], int]:
    by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    by_task: dict[str, dict[str, Any]] = {}
    for row in rescore_rows:
        if row.get("error") or row.get("p_fails") is None:
            continue
        task = str(row["task"])
        by_pair[(str(row.get("report") or ""), task)] = row
        by_task[task] = row

    updated: list[dict[str, Any]] = []
    matched = 0
    for item in valid_items:
        cloned = dict(item)
        if _is_s1_complete(item["system1"]):
            match = by_pair.get((report_name, item["task"]))
            if match is None and allow_task_fallback:
                match = by_task.get(item["task"])
            if match is not None:
                matched += 1
                cloned["post_eval"] = {
                    "p_fails": float(match["p_fails"]),
                    "p_system2": float(match.get("p_system2", match["p_fails"])),
                    "score": float(match.get("score", 2.0)),
                    "usage": dict(match.get("usage") or {}),
                    "seconds": float(match.get("seconds") or 0.0),
                }
        updated.append(cloned)
    return updated, matched


def _pick_saving_threshold(
    sweep: list[dict[str, Any]], *, auto_resolved: int, s2_resolved: int
) -> float:
    target = max(auto_resolved, round(0.85 * s2_resolved))
    eligible = [row for row in sweep if row["resolved"] >= target]
    if not eligible:
        eligible = [row for row in sweep if row["resolved"] >= auto_resolved] or sweep
    best = max(
        eligible,
        key=lambda r: (
            r["usd_saved_pct_vs_s2"],
            r["resolved"],
            -abs(float(r["escalate_threshold"]) - 0.60),
        ),
    )
    return float(best["escalate_threshold"])


def _pick_solving_threshold(sweep: list[dict[str, Any]], *, s2_resolved: int) -> float:
    target = round(0.95 * s2_resolved)
    eligible = [row for row in sweep if row["resolved"] >= target]
    if not eligible:
        max_res = max(row["resolved"] for row in sweep)
        eligible = [row for row in sweep if row["resolved"] == max_res]
    best = max(
        eligible,
        key=lambda r: (
            r["usd_saved_pct_vs_s2"],
            r["resolved"],
            -abs(float(r["escalate_threshold"]) - 0.55),
        ),
    )
    return float(best["escalate_threshold"])


def calibrate_scorer(
    dev_items: list[dict[str, Any]],
    holdout_items: list[dict[str, Any]],
    *,
    token_cap: int = 4500,
    thresholds: tuple[float, ...] = CANDIDATE_THRESHOLDS,
) -> dict[str, Any]:
    """Sweep thresholds on `dev_items` and validate selected presets on `holdout_items`."""
    dev_auto = evaluate_policy(dev_items, policy="cascade", auto_only=True)
    dev_s2_resolved = sum(bool(it["system2"]["resolved"]) for it in dev_items)

    saving_sweep_dev = [
        evaluate_policy(dev_items, policy="cascade", escalate_threshold=t, max_system1_output_tokens=0)
        for t in thresholds
    ]
    solving_sweep_dev = [
        evaluate_policy(
            dev_items, policy="cascade", escalate_threshold=t, max_system1_output_tokens=token_cap
        )
        for t in thresholds
    ]

    t_saving = _pick_saving_threshold(
        saving_sweep_dev, auto_resolved=int(dev_auto["resolved"]), s2_resolved=dev_s2_resolved
    )
    t_solving = _pick_solving_threshold(solving_sweep_dev, s2_resolved=dev_s2_resolved)

    return {
        "auroc": {
            "dev": _scorer_auroc(dev_items),
            "holdout": _scorer_auroc(holdout_items),
            "pooled": _scorer_auroc(dev_items + holdout_items),
        },
        "recommended": {
            "saving_most": {
                "escalate_threshold": t_saving,
                "max_system1_output_tokens": 0,
                "dev": evaluate_policy(dev_items, policy="cascade", escalate_threshold=t_saving),
                "holdout": evaluate_policy(holdout_items, policy="cascade", escalate_threshold=t_saving),
                "pooled": evaluate_policy(
                    dev_items + holdout_items, policy="cascade", escalate_threshold=t_saving
                ),
            },
            "solving_most": {
                "escalate_threshold": t_solving,
                "max_system1_output_tokens": token_cap,
                "dev": evaluate_policy(
                    dev_items,
                    policy="cascade",
                    escalate_threshold=t_solving,
                    max_system1_output_tokens=token_cap,
                ),
                "holdout": evaluate_policy(
                    holdout_items,
                    policy="cascade",
                    escalate_threshold=t_solving,
                    max_system1_output_tokens=token_cap,
                ),
                "pooled": evaluate_policy(
                    dev_items + holdout_items,
                    policy="cascade",
                    escalate_threshold=t_solving,
                    max_system1_output_tokens=token_cap,
                ),
            },
        },
        "sweeps": {
            "saving_most_dev": saving_sweep_dev,
            "solving_most_dev": solving_sweep_dev,
        },
    }


def analyze_report(
    report_path: Path,
    rescores: dict[str, list[dict[str, Any]]] | None = None,
    *,
    token_cap: int = 4500,
    allow_task_fallback: bool = True,
) -> dict[str, Any]:
    """Run stratified split, per-repo summary, baseline controls, and calibration for one report."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    valid = [it for it in (report.get("items") or []) if _is_valid_item(it)]
    dev_ids, holdout_ids = stratified_split([it["task"] for it in valid])
    dev_items = [it for it in valid if it["task"] in dev_ids]
    holdout_items = [it for it in valid if it["task"] in holdout_ids]

    def _controls(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "tasks": len(items),
            "s1_resolved": sum(bool(it["system1"]["resolved"]) for it in items),
            "s2_resolved": sum(bool(it["system2"]["resolved"]) for it in items),
            "s2_usd": round(sum(float(it["system2"].get("usd", 0.0)) for it in items), 4),
            "auto_escalate_only": evaluate_policy(items, policy="cascade", auto_only=True),
            "fluency_only": evaluate_policy(
                items, policy="cascade", auto_only=True, max_system1_output_tokens=token_cap
            ),
        }

    recorded_label = str(report.get("decision_model") or "recorded")
    scorers: dict[str, Any] = {
        recorded_label: calibrate_scorer(dev_items, holdout_items, token_cap=token_cap)
    }
    for label, rows in (rescores or {}).items():
        rescored_items, matched = _apply_rescore(
            valid, report_path.name, rows, allow_task_fallback=allow_task_fallback
        )
        dev_sub = [it for it in rescored_items if it["task"] in dev_ids]
        hold_sub = [it for it in rescored_items if it["task"] in holdout_ids]
        cal = calibrate_scorer(dev_sub, hold_sub, token_cap=token_cap)
        cal["matched_submitted_attempts"] = matched
        scorers[label] = cal

    return {
        "report": report_path.name,
        "s1_model": report.get("s1_model", ""),
        "s2_model": report.get("s2_model", ""),
        "tasks": len(valid),
        "split": {"dev": len(dev_items), "holdout": len(holdout_items)},
        "per_repo": per_repo_summary(valid),
        "controls": {
            "dev": _controls(dev_items),
            "holdout": _controls(holdout_items),
            "pooled": _controls(valid),
        },
        "scorers": scorers,
    }


def _parse_rescore_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"expected label=path.json, got {raw!r}")
    label, _, path_str = raw.partition("=")
    label = label.strip()
    if not label or not path_str.strip():
        raise argparse.ArgumentTypeError(f"expected label=path.json, got {raw!r}")
    return label, Path(path_str.strip())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", type=Path, nargs="+", required=True, help="benchmark report JSON file(s)")
    p.add_argument(
        "--rescore",
        type=_parse_rescore_arg,
        action="append",
        default=[],
        help="rescored attempts as label=path.json (repeatable)",
    )
    p.add_argument("--token-cap", type=int, default=4500, help="output-token cap for fluency_only / solving_most")
    p.add_argument("--output", type=Path, default=None, help="optional path to write the full JSON analysis")
    args = p.parse_args()

    rescores: dict[str, list[dict[str, Any]]] = {}
    for label, path in args.rescore:
        data = json.loads(path.read_text(encoding="utf-8"))
        rescores[label] = list(data.get("items") or [])

    allow_fallback = len(args.report) == 1
    results = [
        analyze_report(path, rescores, token_cap=args.token_cap, allow_task_fallback=allow_fallback)
        for path in args.report
    ]
    payload = results[0] if len(results) == 1 else {"reports": results}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    compact = [
        {
            "report": res["report"],
            "tasks": res["tasks"],
            "split": res["split"],
            "per_repo": {r: v["tasks"] for r, v in res["per_repo"].items()},
            "scorers": {
                name: {
                    "auroc": sc["auroc"],
                    "saving_threshold": sc["recommended"]["saving_most"]["escalate_threshold"],
                    "saving_holdout": {
                        k: sc["recommended"]["saving_most"]["holdout"][k]
                        for k in ("resolved", "total_usd_est", "usd_saved_pct_vs_s2")
                    },
                    "solving_threshold": sc["recommended"]["solving_most"]["escalate_threshold"],
                    "solving_holdout": {
                        k: sc["recommended"]["solving_most"]["holdout"][k]
                        for k in ("resolved", "total_usd_est", "usd_saved_pct_vs_s2")
                    },
                }
                for name, sc in res["scorers"].items()
            },
        }
        for res in results
    ]
    print(json.dumps(compact[0] if len(compact) == 1 else compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
