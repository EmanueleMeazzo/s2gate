"""Offline unit tests for `evals.rescore_attempts`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeDecisionServer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rescore(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "evals"))
    import rescore_attempts

    return rescore_attempts


def _item(task: str, *, exit_status: str = "Submitted", patch_chars: int = 10, resolved: bool = True,
          p_fails: float = 0.4) -> dict:
    return {
        "task": task,
        "system1": {"exit_status": exit_status, "patch_chars": patch_chars, "calls": 7, "resolved": resolved},
        "post_eval": {"p_fails": p_fails},
    }


def test_only_finished_attempts_are_scored_again(rescore, tmp_path: Path) -> None:
    report = tmp_path / "run.json"
    report.write_text(
        json.dumps(
            {
                "items": [
                    _item("a__a-1"),
                    _item("a__a-2", exit_status="TimeExceeded"),
                    _item("a__a-3", patch_chars=0),
                    {"task": "a__a-4", "error": "boom"},
                ]
            }
        ),
        encoding="utf-8",
    )

    attempts = rescore.finished_attempts(report)

    assert [a["task"] for a in attempts] == ["a__a-1"]
    assert attempts[0]["steps"] == 7
    assert attempts[0]["recorded_p_fails"] == 0.4
    assert attempts[0]["diff_path"] == tmp_path / "run.artifacts" / "a__a-1" / "s1.diff"
    assert attempts[0]["context_path"].name == "s1-context.txt"


def test_statements_of_pro_tasks_come_from_their_folders(rescore, tmp_path: Path) -> None:
    for task, text in (("instance_a__a-1", "Fix the parser."), ("instance_a__a-2", "Fix the lexer.")):
        (tmp_path / task / "tests").mkdir(parents=True)
        (tmp_path / task / "instruction.md").write_text(text, encoding="utf-8")
        (tmp_path / task / "tests" / "test.sh").write_text("#!/bin/bash\n", encoding="utf-8")

    assert rescore.task_statements(None, tmp_path) == {
        "instance_a__a-1": "Fix the parser.",
        "instance_a__a-2": "Fix the lexer.",
    }
    with pytest.raises(ValueError, match="--pro-tasks"):
        rescore.task_statements(None, None)


def test_summary_ranks_failing_attempts_against_passing_ones(rescore) -> None:
    rows = [
        {"resolved": True, "p_fails": 0.2, "recorded_p_fails": 0.9},
        {"resolved": True, "p_fails": 0.3, "recorded_p_fails": 0.8},
        {"resolved": False, "p_fails": 0.7, "recorded_p_fails": 0.1},
        {"resolved": False, "error": "no answer"},
    ]

    summary = rescore.summarize(rows)

    assert summary["attempts"] == 4
    assert summary["scored"] == 3
    assert summary["failing"] == 1
    assert summary["auroc_p_fails"] == pytest.approx(1.0)
    assert summary["auroc_recorded_p_fails"] == pytest.approx(0.0)


async def test_a_missing_saved_context_is_reported_not_sent(rescore, tmp_path: Path) -> None:
    attempt = {
        "report": "run.json",
        "task": "a__a-1",
        "resolved": True,
        "steps": 3,
        "recorded_p_fails": 0.4,
        "diff_path": tmp_path / "s1.diff",
        "context_path": tmp_path / "s1-context.txt",
    }

    rows = await rescore.rescore([attempt], {"a__a-1": "goal"}, {"base_url": "http://unused.invalid"}, jobs=1)

    assert "missing" in rows[0]["error"]
    assert "p_fails" not in rows[0]


def test_extract_and_format_trajectory_signals(rescore, tmp_path: Path) -> None:
    session = tmp_path / "s1-session.json"
    session.write_text(
        json.dumps(
            [
                {"role": "system", "content": "prompt"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "bash", "arguments": '{"command": "ls /app"}'}},
                        {"id": "c2", "function": {"name": "bash", "arguments": '{"command": "pytest tests/test_a.py"}'}},
                        {"id": "c3", "function": {"name": "bash", "arguments": '{"command": "pytest tests/test_b.py"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "<returncode>2</returncode>\n<output>missing</output>"},
                {"role": "tool", "tool_call_id": "c2", "content": "<returncode>1</returncode>\n<output>1 failed</output>"},
                {"role": "tool", "tool_call_id": "c3", "content": "<returncode>0</returncode>\n<output>3 passed</output>"},
            ]
        ),
        encoding="utf-8",
    )

    signals = rescore.extract_trajectory_signals(session, tokens_out=1850, steps=11, step_limit=50)
    assert signals["tool_calls"] == 3
    assert signals["nonzero_tool_calls"] == 2
    assert signals["test_runs"] == 2
    assert signals["last_test_returncode"] == 0
    assert signals["last_test_tail"] == "3 passed"

    formatted = rescore.format_trajectory_signals(signals)
    assert "tokens_out=1850" in formatted
    assert "steps=11/50" in formatted
    assert "last_test_returncode=0" in formatted
    assert "3 passed" in formatted


async def test_rescore_with_trajectory_and_fails_only(
    rescore, decision_server: FakeDecisionServer, tmp_path: Path
) -> None:
    art = tmp_path / "run.artifacts" / "a__a-1"
    art.mkdir(parents=True)
    (art / "s1.diff").write_text("diff --git a/x.py b/x.py\n+1\n", encoding="utf-8")
    (art / "s1-context.txt").write_text("1: old", encoding="utf-8")
    (art / "s1-session.json").write_text(
        json.dumps(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "bash", "arguments": '{"command": "pytest -q"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "<returncode>0</returncode>\n<output>2 passed</output>"},
            ]
        ),
        encoding="utf-8",
    )
    report = tmp_path / "run.json"
    report.write_text(
        json.dumps({"s1_steps": 50, "items": [{**_item("a__a-1"), "system1": {**_item("a__a-1")["system1"], "tokens_out": 1200}}]}),
        encoding="utf-8",
    )

    decision_server.reply({"answers": {"fails": {"type": "noul", "noul": 0.22}}, "usage": {"input_tokens": 500}})
    attempts = rescore.finished_attempts(report)
    rows = await rescore.rescore(
        attempts,
        {"a__a-1": "Fix bug"},
        {"provider": "vllm_systemone", "base_url": "http://127.0.0.1:8012/v1"},
        jobs=1,
        with_trajectory=True,
        fails_only=True,
    )

    assert len(rows) == 1
    assert rows[0]["p_fails"] == pytest.approx(0.22)
    sent = decision_server.bodies[0]
    assert "## Local Run Signals" in sent["state"]
    assert "tokens_out=1200" in sent["state"]
    assert "2 passed" in sent["state"]
    assert list(sent["questions"]) == ["fails"]
