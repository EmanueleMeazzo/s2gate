"""Score saved local attempts again with another decision model.

Reads benchmark reports and their ``.artifacts`` folders (``s1.diff`` and
``s1-context.txt`` per task), sends every finished attempt to a decision endpoint with
the request the gate itself sends, and writes each answer next to the test outcome and
the score recorded in the report.

usage:
  python evals/rescore_attempts.py --dataset verified.parquet \\
      --provider vllm_systemone --base-url http://127.0.0.1:8012/v1 --model vllm-sr/d3 \\
      --output rescore-d3.json report-a.json report-b.json

For a SWE-bench Pro report, name the folder of task folders in place of the dataset:
  python evals/rescore_attempts.py --pro-tasks SWE-bench_Pro-os/v2/tasks \\
      --provider openai --api-key-env OPENAI_API_KEY --output rescore-luna.json pro-report.json

A hosted provider needs only its key, for example Jev and Gemini Decision 1:
  python evals/rescore_attempts.py --dataset verified.parquet \\
      --provider typesafe --api-key-env TYPESAFE_API_KEY --output rescore-jev.json report-a.json
  python evals/rescore_attempts.py --dataset verified.parquet \\
      --provider google --api-key-env GEMINI_API_KEY --output rescore-gemini.json report-a.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmark_orchestrator import auroc, load_pro_tasks  # noqa: E402

from s2gate.backends import PROVIDERS, BackendError, DecisionClient  # noqa: E402

_RETURNCODE_RE = re.compile(r"<returncode>(-?\d+)</returncode>")
_OUTPUT_RE = re.compile(r"<output>(.*?)</output>", re.DOTALL)
_TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|unittest|tox|nosetests|ansible-test)\b", re.IGNORECASE)
_SCORE5_CRITERIA = [
    "Very unlikely to resolve it",
    "Unlikely to resolve it",
    "Could go either way",
    "Likely to resolve it",
    "Very likely to resolve it",
]


def task_statements(dataset: Path | None, pro_tasks: Path | None) -> dict[str, str]:
    """The statement of every task, from a SWE-bench Verified parquet file or from Pro task folders."""
    if pro_tasks is not None:
        return {row["instance_id"]: row["problem_statement"] for row in load_pro_tasks(pro_tasks)}
    if dataset is None:
        raise ValueError("pass --dataset or --pro-tasks")
    import pyarrow.parquet as pq

    table = pq.read_table(dataset, columns=["instance_id", "problem_statement"])
    return {row["instance_id"]: row["problem_statement"] for row in table.to_pylist()}


def finished_attempts(report_path: Path) -> list[dict[str, Any]]:
    """The attempts of one report that the gate scored: submitted, with a patch."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    artifacts = report_path.with_suffix(".artifacts")
    step_limit = int(report.get("s1_steps") or 0)
    attempts = []
    for item in report.get("items") or []:
        s1 = item.get("system1") or {}
        if item.get("error") or s1.get("exit_status") != "Submitted" or not s1.get("patch_chars"):
            continue
        folder = artifacts / item["task"]
        attempts.append(
            {
                "report": report_path.name,
                "task": item["task"],
                "resolved": bool(s1.get("resolved")),
                "steps": int(s1.get("calls") or 0),
                "tokens_out": int(s1.get("tokens_out") or 0),
                "step_limit": step_limit,
                "recorded_p_fails": (item.get("post_eval") or {}).get("p_fails"),
                "diff_path": folder / "s1.diff",
                "context_path": folder / "s1-context.txt",
                "session_path": folder / "s1-session.json",
            }
        )
    return attempts


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(b.get("text") or "") for b in content if isinstance(b, dict)]
        return "\n".join(parts)
    return ""


def _tool_command(call: dict[str, Any]) -> str:
    fn = call.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except ValueError:
            return args
        if isinstance(parsed, dict):
            return str(parsed.get("command") or parsed.get("cmd") or args)
    elif isinstance(args, dict):
        return str(args.get("command") or args.get("cmd") or "")
    return str(fn.get("name") or "")


def extract_trajectory_signals(
    session_path: Path,
    *,
    tokens_out: int = 0,
    steps: int = 0,
    step_limit: int = 0,
) -> dict[str, Any]:
    """Extract compact execution and test-run signals from an agent `s1-session.json` log."""
    base: dict[str, Any] = {
        "tokens_out": tokens_out,
        "steps": steps,
        "step_limit": step_limit,
        "tool_calls": 0,
        "nonzero_tool_calls": 0,
        "test_runs": 0,
        "last_test_returncode": None,
        "last_test_tail": "",
    }
    if not session_path.is_file():
        return base
    try:
        messages = json.loads(session_path.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        return base
    if not isinstance(messages, list):
        return base

    commands_by_id: dict[str, str] = {}
    ordered_calls: list[tuple[str, str]] = []
    tool_outputs: list[tuple[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            for call in msg.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                cid = str(call.get("id") or "")
                cmd = _tool_command(call)
                ordered_calls.append((cid, cmd))
                if cid:
                    commands_by_id[cid] = cmd
        elif role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            tool_outputs.append((cid, _message_text(msg.get("content"))))

    tool_calls = len(ordered_calls) if ordered_calls else len(tool_outputs)
    nonzero = 0
    test_runs = 0
    last_test_rc: int | None = None
    last_test_tail = ""
    for idx, (cid, text) in enumerate(tool_outputs):
        cmd = commands_by_id.get(cid, "")
        if not cmd and idx < len(ordered_calls):
            cmd = ordered_calls[idx][1]
        rc_match = _RETURNCODE_RE.search(text)
        rc = int(rc_match.group(1)) if rc_match else None
        if rc is not None and rc != 0:
            nonzero += 1
        if cmd and _TEST_CMD_RE.search(cmd):
            test_runs += 1
            last_test_rc = rc
            out_match = _OUTPUT_RE.search(text)
            body = out_match.group(1) if out_match else text
            last_test_tail = body.strip()[-400:]

    return {
        **base,
        "tool_calls": tool_calls,
        "nonzero_tool_calls": nonzero,
        "test_runs": test_runs,
        "last_test_returncode": last_test_rc,
        "last_test_tail": last_test_tail,
    }


def format_trajectory_signals(signals: dict[str, Any]) -> str:
    """Render trajectory signals as a compact section for the decision prompt."""
    steps_str = (
        f"{signals['steps']}/{signals['step_limit']}"
        if int(signals.get("step_limit") or 0) > 0
        else str(signals.get("steps", 0))
    )
    lines = [
        f"tokens_out={signals.get('tokens_out', 0)}",
        f"steps={steps_str}",
        (
            f"tool_calls={signals.get('tool_calls', 0)}, "
            f"nonzero_tool_calls={signals.get('nonzero_tool_calls', 0)}, "
            f"test_runs={signals.get('test_runs', 0)}"
        ),
    ]
    if signals.get("last_test_returncode") is not None:
        lines.append(f"last_test_returncode={signals['last_test_returncode']}")
    tail = str(signals.get("last_test_tail") or "").strip()
    if tail:
        lines.append("last_test_output_tail:")
        lines.append(tail)
    return "\n".join(lines)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("p_fails") is not None]
    fails = [not r["resolved"] for r in scored]
    recorded = [r for r in scored if r.get("recorded_p_fails") is not None]
    return {
        "attempts": len(rows),
        "scored": len(scored),
        "failing": sum(fails),
        "auroc_p_fails": auroc([r["p_fails"] for r in scored], fails),
        "auroc_recorded_p_fails": auroc(
            [r["recorded_p_fails"] for r in recorded], [not r["resolved"] for r in recorded]
        ),
    }


def _prob(value: Any, what: str) -> float:
    try:
        prob = float(value)
    except (TypeError, ValueError):
        prob = math.nan
    if not math.isfinite(prob):
        raise BackendError(f"Decision response has no usable {what} (got {value!r})")
    return max(0.0, min(1.0, prob))


async def _score_custom(
    client: DecisionClient,
    goal: str,
    diff: str,
    context: str,
    *,
    steps: int,
    signals_text: str,
    fails_only: bool,
) -> dict[str, Any]:
    diff_cut = diff[: client.max_diff_chars]
    ctx_cut = context[: client.max_context_chars]
    state = (
        f"## Issue\n{goal}\n\n"
        f"## System 1 Exit\nexit_status=Submitted, steps={steps}\n\n"
        f"## Candidate Patch\n```diff\n{diff_cut}\n```"
    )
    if ctx_cut.strip():
        state += f"\n\n## Source Context\n{ctx_cut}"
    if signals_text:
        state += f"\n\n## Local Run Signals\n{signals_text}"
    questions: dict[str, Any] = {
        "fails": {
            "type": "noul",
            "instructions": "Will this candidate patch fail the project's test suite?",
        }
    }
    if not fails_only:
        questions["score5"] = {
            "type": "score",
            "instructions": "How likely is this candidate patch to resolve the issue completely?",
            "criteria": list(_SCORE5_CRITERIA),
        }
        questions["route"] = {
            "type": "choice",
            "instructions": "Should this candidate patch be accepted from System 1 or escalated to a frontier System 2 model?",
            "criteria": {
                "system1": "Patch cleanly resolves the issue and can be accepted",
                "system2": "Patch is incomplete, risky, or broken and should escalate to System 2",
            },
        }
    body = await client.query(state, questions)
    answers = body.get("answers") if isinstance(body.get("answers"), dict) else {}
    fails_ans = answers.get("fails") if isinstance(answers.get("fails"), dict) else {}
    p_fails = _prob(fails_ans.get("noul"), "answers.fails.noul")
    route_ans = answers.get("route") if isinstance(answers.get("route"), dict) else {}
    route_probs = route_ans.get("probabilities") if isinstance(route_ans.get("probabilities"), dict) else {}
    try:
        p_s2 = max(0.0, min(1.0, float(route_probs.get("system2"))))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        p_s2 = p_fails
    score5_ans = answers.get("score5") if isinstance(answers.get("score5"), dict) else {}
    try:
        score = float(score5_ans.get("score"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        score = 2.0
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    return {
        "p_fails": p_fails,
        "p_system2": p_s2,
        "score": score,
        "usage": usage,
        "seconds": client.last_seconds,
    }


async def rescore(
    attempts: list[dict[str, Any]],
    goals: dict[str, str],
    client_args: dict[str, Any],
    jobs: int,
    *,
    with_trajectory: bool = False,
    fails_only: bool = False,
) -> list[dict[str, Any]]:
    gate = asyncio.Semaphore(max(1, jobs))

    async def one(attempt: dict[str, Any]) -> dict[str, Any]:
        row = {k: v for k, v in attempt.items() if not k.endswith("_path")}
        if not attempt["diff_path"].is_file() or not attempt["context_path"].is_file():
            return {**row, "error": "the saved patch or its source context is missing"}
        diff = attempt["diff_path"].read_text(encoding="utf-8", errors="replace")
        context = attempt["context_path"].read_text(encoding="utf-8", errors="replace")
        signals_text = ""
        if with_trajectory:
            session_path = attempt.get("session_path")
            if isinstance(session_path, Path):
                signals = extract_trajectory_signals(
                    session_path,
                    tokens_out=int(attempt.get("tokens_out") or 0),
                    steps=int(attempt.get("steps") or 0),
                    step_limit=int(attempt.get("step_limit") or 0),
                )
                signals_text = format_trajectory_signals(signals)
        async with gate:
            try:
                client = DecisionClient(**client_args)
                if with_trajectory or fails_only:
                    scored_dict = await _score_custom(
                        client,
                        goals[attempt["task"]],
                        diff,
                        context,
                        steps=attempt["steps"],
                        signals_text=signals_text,
                        fails_only=fails_only,
                    )
                    return {**row, **scored_dict}
                scored = await client.score_attempt(
                    goals[attempt["task"]], diff, context, steps=attempt["steps"]
                )
            except BackendError as exc:
                return {**row, "error": str(exc)[:300]}
        return {
            **row,
            "p_fails": scored.p_fails,
            "p_system2": scored.p_system2,
            "score": scored.score,
            "usage": scored.usage,
            "seconds": scored.seconds,
        }

    return list(await asyncio.gather(*(one(a) for a in attempts)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reports", type=Path, nargs="+")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="parquet file of SWE-bench Verified tasks")
    source.add_argument("--pro-tasks", type=Path, help="folder of SWE-bench Pro V2 task folders")
    p.add_argument("--provider", choices=tuple(PROVIDERS), default="vllm_systemone")
    p.add_argument("--base-url", default="", help="default: the provider's usual endpoint")
    p.add_argument("--model", default="", help="default: the provider's usual model")
    p.add_argument("--api-key-env", default="", help="environment variable holding the key, if one is needed")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument(
        "--with-trajectory",
        action="store_true",
        help="append Local Run Signals (tokens_out, steps, tool errors, last test run) from s1-session.json",
    )
    p.add_argument(
        "--fails-only",
        action="store_true",
        help="ask only the `fails` noul question (omits `score5` and `route`)",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    goals = task_statements(args.dataset, args.pro_tasks)
    attempts = [a for path in args.reports for a in finished_attempts(path)]
    client_args = {
        "provider": args.provider,
        "base_url": args.base_url,
        "model": args.model,
        "api_key": os.environ.get(args.api_key_env, "") if args.api_key_env else "",
        "timeout_seconds": args.timeout,
    }
    try:
        model = DecisionClient(**client_args).model
    except BackendError as exc:
        p.error(str(exc))
    rows = asyncio.run(
        rescore(
            attempts,
            goals,
            client_args,
            args.jobs,
            with_trajectory=args.with_trajectory,
            fails_only=args.fails_only,
        )
    )
    by_report = {
        path.name: summarize([r for r in rows if r["report"] == path.name]) for path in args.reports
    }
    result = {
        "decision_model": model,
        "provider": args.provider,
        "with_trajectory": args.with_trajectory,
        "fails_only": args.fails_only,
        "summary": {"all": summarize(rows), **by_report},
        "items": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
