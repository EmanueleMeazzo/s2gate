"""Offline tests for `evals.analyze_abort` and `evals/results/abort-pro136.json`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ab(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evals"))
    import analyze_abort

    return analyze_abort


def _write_session(art_dir: Path, task: str, turns: list[tuple[int, float]]) -> None:
    task_dir = art_dir / task
    task_dir.mkdir(parents=True, exist_ok=True)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix"}]
    for idx, (tok_out, ts) in enumerate(turns):
        msgs.append(
            {
                "role": "assistant",
                "content": f"step {idx + 1}",
                "extra": {
                    "timestamp": ts,
                    "response": {"usage": {"completion_tokens": tok_out}},
                },
            }
        )
    (task_dir / "s1-session.json").write_text(json.dumps(msgs), encoding="utf-8")


def test_analyze_abort_synthetic_trajectories_and_retry_precedence(ab, tmp_path: Path) -> None:
    base_art = tmp_path / "base.artifacts"
    retry_art = tmp_path / "retry.artifacts"

    # t1: unfinished, crosses 4500 tokens at t=150 out of [100..200] -> saves 50% S1 time
    _write_session(base_art, "t1", [(2000, 100.0), (3000, 150.0), (1000, 200.0)])
    # t2: submitted and solves locally cleanly with 1200 tokens over [100..160]
    _write_session(base_art, "t2", [(600, 100.0), (600, 160.0)])
    # Retry overrides t1 with earlier abort timestamp at 120.0 (20% of [100..200])
    _write_session(retry_art, "t1", [(1000, 100.0), (3600, 120.0), (500, 200.0)])

    items = [
        {
            "task": "t1",
            "system1": {
                "exit_status": "LimitsExceeded",
                "patch_chars": 0,
                "tokens_out": 5100,
                "calls": 10,
                "seconds": 200.0,
                "resolved": False,
            },
            "system2": {"usd": 0.60, "resolved": True},
        },
        {
            "task": "t2",
            "system1": {
                "exit_status": "Submitted",
                "patch_chars": 80,
                "tokens_out": 1200,
                "calls": 2,
                "seconds": 60.0,
                "resolved": True,
            },
            "system2": {"usd": 0.40, "resolved": True},
        },
    ]

    tok_rows = ab.analyze_token_abort(items, [base_art, retry_art], caps=(4500,))
    assert len(tok_rows) == 1
    row = tok_rows[0]
    assert row["missing_sessions"] == 0
    assert row["aborted"] == 1
    assert row["solved"] == 2
    assert row["cloud_usd"] == pytest.approx(0.60)
    # 20% of t1 (40s) + all 60s of t2 = 100s vs 260s baseline
    assert row["s1_minutes_with_abort"] == pytest.approx(100.0 / 60.0, abs=0.02)

    time_rows = ab.analyze_time_abort(items, caps_seconds=(100,))
    assert time_rows[0]["aborted"] == 1
    assert time_rows[0]["s1_minutes_with_abort"] == pytest.approx(160.0 / 60.0, abs=0.02)

    step_rows = ab.analyze_step_abort(items, [base_art, retry_art], caps_steps=(1,))
    assert step_rows[0]["aborted"] == 2
    assert step_rows[0]["missing_sessions"] == 0

    rep_path = tmp_path / "report.json"
    rep_path.write_text(json.dumps({"s1_model": "q", "s2_model": "s2", "items": items}), encoding="utf-8")
    rc = ab.main(["--report", str(rep_path), "--artifacts", str(base_art), "--artifacts", str(retry_art)])
    assert rc == 0


def test_committed_abort_pro136_summary_is_well_formed() -> None:
    path = ROOT / "evals" / "results" / "abort-pro136.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["runs"]) == {"qwen4-pro136", "inkling-pro136"}
    for key in ("qwen4-pro136", "inkling-pro136"):
        run = data["runs"][key]
        assert run["tasks"] == 136
        assert all(row["missing_sessions"] == 0 for row in run["token_cap_abort"])
        assert all(row["missing_sessions"] == 0 for row in run["step_cap_abort"])
        row_4500 = next(r for r in run["token_cap_abort"] if r["max_output_tokens"] == 4500)
        assert row_4500["s1_time_saved_pct"] > 30.0
    assert sys.version_info >= (3, 11)
