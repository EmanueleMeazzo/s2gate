"""Reproducible evaluation harness for decision-model optimization modes.

Exercises `DecisionClient` (`score_attempt`, `score_attempt_by_file`, `compare_attempts`,
`score_progress`) and `compute_risk` against saved `benchmark_orchestrator.py` reports
and `.artifacts/` directories, or summarizes saved JSON results offline via `--summarize-only`.

usage:
  python evals/experiment_decision.py \\
      --report evals/results/orchestrator-inkling-pro136.json \\
      --pro-tasks /path/to/SWE-bench_Pro-os/v2/tasks \\
      --provider vllm_systemone --base-url http://127.0.0.1:8012/v1 \\
      --mode per-file --output out/decision-exp.json

  python evals/experiment_decision.py --summarize-only out/decision-exp.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s2gate.backends.decision import PROVIDERS, DecisionClient  # noqa: E402
from s2gate.orchestrator import compute_risk  # noqa: E402


def compute_auroc(scores: Sequence[float], is_fail: Sequence[bool]) -> float | None:
    """Rank-based AUROC where `is_fail=True` is the positive class."""
    pos = [s for s, y in zip(scores, is_fail, strict=True) if y]
    neg = [s for s, y in zip(scores, is_fail, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def summarize_experiment(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute pure offline scorecard statistics over experiment item records.

    Supported optional fields per record:
      - `s1_resolved`: bool (for pointwise risk & progress scoring)
      - `p_fails`: float in [0, 1]
      - `score`: float in [0, 4]
      - `tokens_out`: int
      - `per_file_p_fails`, `per_file_score`: floats (per-file aggregate)
      - `progress_risk`, `will_fail`: floats in [0, 1]
      - `pairwise`: `{preferred, p_a_better, p_b_better, p_both_bad, swap_consistent}`,
        plus optional `a_resolved`, `b_resolved` booleans for pair accuracy.
    """
    rows = list(records)
    n = len(rows)
    summary: dict[str, Any] = {"records": n}
    if n == 0:
        return summary

    pointwise_rows = [
        r for r in rows if r.get("s1_resolved") is not None and r.get("p_fails") is not None
    ]
    if pointwise_rows:
        y_fail = [not bool(r["s1_resolved"]) for r in pointwise_rows]
        fails_n = sum(1 for y in y_fail if y)
        pw_summary: dict[str, Any] = {
            "n": len(pointwise_rows),
            "fail": fails_n,
            "auroc_p_fails": compute_auroc(
                [float(r["p_fails"]) for r in pointwise_rows], y_fail
            ),
        }
        if all(r.get("score") is not None for r in pointwise_rows):
            for mode in ("score5", "blend", "hybrid"):
                risks = [
                    compute_risk(
                        float(r["p_fails"]),
                        float(r["score"]),
                        risk_mode=mode,
                        tokens_out=int(r.get("tokens_out") or 0),
                    )
                    for r in pointwise_rows
                ]
                pw_summary[f"auroc_{mode}"] = compute_auroc(risks, y_fail)
        summary["pointwise"] = pw_summary

    per_file_rows = [
        r for r in rows if r.get("s1_resolved") is not None and r.get("per_file_p_fails") is not None
    ]
    if per_file_rows:
        y_pf = [not bool(r["s1_resolved"]) for r in per_file_rows]
        pf_summary: dict[str, Any] = {
            "n": len(per_file_rows),
            "fail": sum(1 for y in y_pf if y),
            "auroc_per_file_p_fails": compute_auroc(
                [float(r["per_file_p_fails"]) for r in per_file_rows], y_pf
            ),
        }
        if all(r.get("per_file_score") is not None for r in per_file_rows):
            pf_summary["auroc_per_file_score5"] = compute_auroc(
                [
                    compute_risk(0.0, float(r["per_file_score"]), risk_mode="score5")
                    for r in per_file_rows
                ],
                y_pf,
            )
        summary["per_file"] = pf_summary

    prog_rows = [
        r for r in rows if r.get("s1_resolved") is not None and r.get("progress_risk") is not None
    ]
    if prog_rows:
        y_pr = [not bool(r["s1_resolved"]) for r in prog_rows]
        pr_summary: dict[str, Any] = {
            "n": len(prog_rows),
            "fail": sum(1 for y in y_pr if y),
            "auroc_progress_risk": compute_auroc(
                [float(r["progress_risk"]) for r in prog_rows], y_pr
            ),
        }
        if all(r.get("will_fail") is not None for r in prog_rows):
            pr_summary["auroc_will_fail"] = compute_auroc(
                [float(r["will_fail"]) for r in prog_rows], y_pr
            )
        summary["progress"] = pr_summary

    pair_rows = [r for r in rows if isinstance(r.get("pairwise"), dict)]
    if pair_rows:
        consistent = sum(1 for r in pair_rows if r["pairwise"].get("swap_consistent"))
        disagreements = [
            r
            for r in pair_rows
            if r.get("a_resolved") is not None
            and r.get("b_resolved") is not None
            and bool(r["a_resolved"]) != bool(r["b_resolved"])
        ]
        correct = 0
        for r in disagreements:
            pref = r["pairwise"].get("preferred")
            if (pref == "A" and r["a_resolved"]) or (pref == "B" and r["b_resolved"]):
                correct += 1
        summary["pairwise"] = {
            "pairs": len(pair_rows),
            "swap_consistent": consistent,
            "swap_consistency_rate": round(consistent / len(pair_rows), 4),
            "one_pass_one_fail_n": len(disagreements),
            "one_pass_one_fail_correct": correct,
            "one_pass_one_fail_accuracy": (
                round(correct / len(disagreements), 4) if disagreements else None
            ),
        }

    return summary


async def _run_live(args: argparse.Namespace) -> dict[str, Any]:
    from rescore_attempts import finished_attempts, task_statements  # type: ignore[import-not-found]

    goals = task_statements(args.dataset, args.pro_tasks)
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    spec = PROVIDERS[args.provider]
    client = DecisionClient(
        provider=args.provider,
        base_url=args.base_url or spec.default_base_url,
        model=args.model or spec.default_model,
        api_key=api_key,
    )

    sem = asyncio.Semaphore(max(1, args.concurrency))
    records: list[dict[str, Any]] = []

    if args.mode == "pairwise":
        if len(args.report) != 2:
            raise ValueError("--mode pairwise requires exactly two --report arguments.")
        atts_a = {it["task"]: it for it in finished_attempts(args.report[0])}
        atts_b = {it["task"]: it for it in finished_attempts(args.report[1])}
        shared = sorted(set(atts_a) & set(atts_b))
        if args.limit > 0:
            shared = shared[: args.limit]

        async def _eval_pair(task: str) -> dict[str, Any]:
            a, b = atts_a[task], atts_b[task]
            diff_a = Path(a["diff_path"]).read_text(encoding="utf-8", errors="replace")
            ctx_a = (
                Path(a["context_path"]).read_text(encoding="utf-8", errors="replace")
                if Path(a["context_path"]).is_file()
                else ""
            )
            diff_b = Path(b["diff_path"]).read_text(encoding="utf-8", errors="replace")
            ctx_b = (
                Path(b["context_path"]).read_text(encoding="utf-8", errors="replace")
                if Path(b["context_path"]).is_file()
                else ""
            )
            async with sem:
                comp = await client.compare_attempts(
                    goals[task],
                    diff_a,
                    diff_b,
                    context_a=ctx_a,
                    context_b=ctx_b,
                    steps_a=a["steps"],
                    steps_b=b["steps"],
                )
            return {
                "task": task,
                "a_resolved": bool(a["resolved"]),
                "b_resolved": bool(b["resolved"]),
                "pairwise": comp.model_dump(),
            }

        records = await asyncio.gather(*(_eval_pair(t) for t in shared))
    else:
        atts: list[dict[str, Any]] = []
        for rep in args.report:
            atts.extend(finished_attempts(rep))
        if args.limit > 0:
            atts = atts[: args.limit]

        async def _eval_item(it: dict[str, Any]) -> dict[str, Any]:
            task = it["task"]
            diff = Path(it["diff_path"]).read_text(encoding="utf-8", errors="replace")
            ctx = (
                Path(it["context_path"]).read_text(encoding="utf-8", errors="replace")
                if Path(it["context_path"]).is_file()
                else ""
            )
            row: dict[str, Any] = {
                "report": it["report"],
                "task": task,
                "s1_resolved": bool(it["resolved"]),
                "tokens_out": int(it["tokens_out"]),
                "steps": int(it["steps"]),
            }
            async with sem:
                scored = await client.score_attempt(goals[task], diff, ctx, steps=it["steps"])
                row["p_fails"] = scored.p_fails
                row["score"] = scored.score
                if args.mode in ("all", "per-file"):
                    pf = await client.score_attempt_by_file(
                        goals[task], diff, ctx, steps=it["steps"]
                    )
                    row["per_file_p_fails"] = pf.p_fails
                    row["per_file_score"] = pf.score
            return row

        records = await asyncio.gather(*(_eval_item(it) for it in atts))

    return {
        "provider": args.provider,
        "model": client.model,
        "mode": args.mode,
        "summary": summarize_experiment(records),
        "records": records,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--pro-tasks", type=Path, default=None)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="vllm_systemone")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--api-key-env", default="S2GATE_DECISION_API_KEY")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=("all", "per-file", "pairwise"),
        default="per-file",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summarize-only", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.summarize_only is not None:
        raw = json.loads(args.summarize_only.read_text(encoding="utf-8"))
        records = raw.get("records") or raw.get("items") or []
        print(json.dumps(summarize_experiment(records), indent=2))
        return 0

    if not args.report:
        parser.error("pass at least one --report or --summarize-only")

    result = asyncio.run(_run_live(args))
    payload = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
